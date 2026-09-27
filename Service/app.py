import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

# Ensure root workspace directory is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Force UTF-8 encoding on stdout/stderr to prevent Windows cp1252 UnicodeEncodeError on emojis
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, BackgroundTasks, Header
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
import json

from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

from Service.db import init_db, get_db, DetectionEvent, HumanAnnotation
from Service.storage import MinIOStorage
from Service.queue_manager import RedisQueueManager
from Service.config_utils import get_env_with_fallback

# Prometheus Metrics
INGEST_COUNTER = Counter('frames_ingested_total', 'Total frames ingested via Gateway', ['status'])
INGEST_LATENCY = Histogram('ingest_latency_seconds', 'Latency of /ingest endpoint processing')
REDIS_QUEUE_GAUGE = Gauge('redis_queue_length', 'Pending queue tasks count')

app = FastAPI(
    title="Wildlife Intrusion Gateway", 
    description="Asynchronous Ingestion Service for Wildlife Camera Stream Frames",
    version="1.0.0"
)

# Lazy initializations to handle docker-compose dependencies gracefully
storage = None
queue = None

# Load authorized camera tokens from environment variable
raw_tokens = get_env_with_fallback("CAMERA_TOKENS", "cam_secret_token_default")
CAMERA_TOKENS = set(
    token.strip() 
    for token in raw_tokens.split(",") 
    if token.strip()
)

@app.on_event("startup")
def startup_event():
    global storage, queue
    init_db()
    storage = MinIOStorage()
    queue = RedisQueueManager()

@app.get("/health")
def health_check():
    q_len = queue.get_length() if queue else 0
    return {
        "status": "healthy",
        "redis_queue_length": q_len,
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/ingest")
async def ingest_image(
    file: UploadFile = File(...),
    x_camera_token: str = Header(None)
):
    global storage, queue
    start_time = datetime.utcnow()
    
    # Authenticate request
    if CAMERA_TOKENS and (not x_camera_token or x_camera_token not in CAMERA_TOKENS):
        INGEST_COUNTER.labels(status='401').inc()
        raise HTTPException(
            status_code=401, 
            detail="Unauthorized: Invalid or missing camera token"
        )
        
    if not file:
        INGEST_COUNTER.labels(status='400').inc()
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    # Generate unique filename for MinIO
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    unique_id = uuid.uuid4().hex
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    s3_key = f"raw/{timestamp}_{unique_id}{ext}"
    
    try:
        # Upload to MinIO directly from the incoming file stream
        storage.upload_fileobj(file.file, s3_key)
        
        # Enqueue the processing task metadata
        task = {
            "s3_key": s3_key,
            "timestamp": datetime.utcnow().isoformat()
        }
        queue.enqueue(task)
        
        elapsed = (datetime.utcnow() - start_time).total_seconds()
        INGEST_LATENCY.observe(elapsed)
        INGEST_COUNTER.labels(status='200').inc()
        
        return {
            "status": "received", 
            "s3_key": s3_key, 
            "message": "Image enqueued for inference worker successfully."
        }
    except Exception as e:
        INGEST_COUNTER.labels(status='500').inc()
        print(f"❌ Error during ingestion of {file.filename}: {e}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")

@app.post("/retrain")
async def trigger_retrain(background_tasks: BackgroundTasks):
    """Triggers automated model retraining run in the background"""
    from Service.automated_retrain import run_automated_retraining
    background_tasks.add_task(run_automated_retraining)
    return {
        "status": "retraining_triggered", 
        "message": "Automated retraining loop running in background."
    }

class ReviewSubmitRequest(BaseModel):
    s3_key: str
    species: str
    bbox: str # "[x, y, w, h]"

@app.get("/review/pending")
def get_pending_reviews(db: Session = Depends(get_db)):
    """Fetch uncertain detections for human review (Active Learning)"""
    # Using 60% to 75% confidence as our uncertainty sweet spot
    unc_min = get_env_with_fallback("UNCERTAINTY_MIN", 0.60, float)
    unc_max = get_env_with_fallback("UNCERTAINTY_MAX", 0.75, float)
    uncertain_events = db.query(DetectionEvent).filter(
        DetectionEvent.confidence >= unc_min,
        DetectionEvent.confidence <= unc_max
    ).order_by(DetectionEvent.timestamp.desc()).limit(20).all()
    
    return [event.to_dict() for event in uncertain_events]

@app.post("/review/submit")
def submit_human_review(request: ReviewSubmitRequest, db: Session = Depends(get_db)):
    """Submit human-verified bounding box and class"""
    annotation = HumanAnnotation(
        s3_key=request.s3_key,
        species=request.species,
        bbox=request.bbox
    )
    db.add(annotation)
    db.commit()
    db.refresh(annotation)
    return {"status": "success", "annotation": annotation.to_dict()}

@app.get("/metrics")
def get_metrics(db: Session = Depends(get_db)):
    """Exposes Prometheus text format metrics for Prometheus scraper & Grafana"""
    q_len = queue.get_length() if queue else 0
    REDIS_QUEUE_GAUGE.set(q_len)
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
