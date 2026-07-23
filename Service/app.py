import os
import uuid
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, BackgroundTasks, Header
from fastapi.responses import PlainTextResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel
import json

from Service.db import init_db, get_db, DetectionEvent, HumanAnnotation
from Service.storage import MinIOStorage
from Service.queue_manager import RedisQueueManager

app = FastAPI(
    title="Wildlife Intrusion Gateway", 
    description="Asynchronous Ingestion Service for Wildlife Camera Stream Frames",
    version="1.0.0"
)

# Lazy initializations to handle docker-compose dependencies gracefully
storage = None
queue = None

# Load authorized camera tokens from environment variable
CAMERA_TOKENS = set(
    token.strip() 
    for token in os.getenv("CAMERA_TOKENS", "cam_secret_token_default").split(",") 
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
    
    # Authenticate request
    if CAMERA_TOKENS and (not x_camera_token or x_camera_token not in CAMERA_TOKENS):
        raise HTTPException(
            status_code=401, 
            detail="Unauthorized: Invalid or missing camera token"
        )
        
    if not file:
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
        
        return {
            "status": "queued",
            "s3_key": s3_key
        }
    except Exception as e:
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
    # Using 30% to 60% confidence as our uncertainty sweet spot
    uncertain_events = db.query(DetectionEvent).filter(
        DetectionEvent.confidence > 0.30,
        DetectionEvent.confidence < 0.60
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
    """Exposes Prometheus text format metrics for KEDA/Kubernetes scaling"""
    q_len = queue.get_length() if queue else 0
    
    try:
        total_events = db.query(DetectionEvent).count()
        boundary_crossings = db.query(DetectionEvent).filter(DetectionEvent.boundary_crossed == True).count()
    except Exception as db_err:
        print(f"⚠️ Failed to query metrics DB: {db_err}")
        total_events = 0
        boundary_crossings = 0

    metrics_lines = [
        f"# HELP wildlife_queue_length Current number of pending image tasks in the Redis queue",
        f"# TYPE wildlife_queue_length gauge",
        f"wildlife_queue_length {q_len}",
        f"# HELP wildlife_total_detections Total number of recorded animal detections",
        f"# TYPE wildlife_total_detections counter",
        f"wildlife_total_detections {total_events}",
        f"# HELP wildlife_boundary_crossings Total number of animal boundary crossings detected",
        f"# TYPE wildlife_boundary_crossings counter",
        f"wildlife_boundary_crossings {boundary_crossings}"
    ]
    return PlainTextResponse("\n".join(metrics_lines) + "\n")
