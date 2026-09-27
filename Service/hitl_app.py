import os
import sys
import uuid
import json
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

from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, BackgroundTasks
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import List, Optional

from Service.db import init_db, get_db, DetectionEvent, HumanAnnotation, RetrainLog, get_new_annotations_count
from Service.storage import MinIOStorage
from Service.queue_manager import RedisQueueManager
from Service.config_utils import get_env_with_fallback

from fastapi.middleware.cors import CORSMiddleware

try:
    from prometheus_client import Counter, Gauge, generate_latest, CONTENT_TYPE_LATEST
    HUMAN_ANNOTATIONS_COUNTER = Counter('human_annotations_total', 'Total human ground truth annotations submitted')
    UNCERTAIN_EVENTS_GAUGE = Gauge('uncertain_events_pending', 'Pending uncertain detection events count')
except ImportError:
    class DummyMetric:
        def inc(self, *args, **kwargs): pass
        def set(self, *args, **kwargs): pass
    HUMAN_ANNOTATIONS_COUNTER = DummyMetric()
    UNCERTAIN_EVENTS_GAUGE = DummyMetric()
    generate_latest = lambda: b""
    CONTENT_TYPE_LATEST = "text/plain"

app = FastAPI(
    title="Wildlife HITL Active Learning Service",
    description="Dedicated Microservice for Multi-Box Human-in-the-Loop Annotation, Hyperparameter Tuning & Retraining",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

storage = None
queue = None

UNCERTAINTY_MIN = get_env_with_fallback("UNCERTAINTY_MIN", 0.60, float)
UNCERTAINTY_MAX = get_env_with_fallback("UNCERTAINTY_MAX", 0.75, float)

@app.on_event("startup")
def startup_event():
    global storage, queue
    try:
        init_db()
    except Exception as db_err:
        print(f"⚠️ DB init notice: {db_err}")
    try:
        storage = MinIOStorage()
    except Exception as s3_err:
        print(f"⚠️ MinIO storage notice: {s3_err}")
    try:
        queue = RedisQueueManager()
    except Exception as q_err:
        print(f"⚠️ Redis queue notice: {q_err}")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "hitl-service",
        "port": 8001,
        "timestamp": datetime.utcnow().isoformat()
    }

class AnnotationItem(BaseModel):
    species: str
    bbox: list  # [x1, y1, x2, y2]

class MultiReviewSubmitRequest(BaseModel):
    s3_key: str
    annotations: List[AnnotationItem]

class RetrainParamsRequest(BaseModel):
    epochs: int = 10
    batch_size: int = 8
    lr0: float = 0.01
    optimizer: str = "AdamW"

@app.get("/review/pending")
def get_pending_reviews(db: Session = Depends(get_db)):
    """Fetch uncertain detections (confidence between UNCERTAINTY_MIN and UNCERTAINTY_MAX) for human review"""
    uncertain_events = db.query(DetectionEvent).filter(
        DetectionEvent.confidence >= UNCERTAINTY_MIN,
        DetectionEvent.confidence <= UNCERTAINTY_MAX
    ).order_by(DetectionEvent.timestamp.desc()).limit(30).all()
    
    return [event.to_dict() for event in uncertain_events]

@app.get("/review/stats")
def get_review_stats(db: Session = Depends(get_db)):
    """Returns pending count, new human labels created since last retrain, and threshold warning recommendation"""
    pending_count = db.query(DetectionEvent).filter(
        DetectionEvent.confidence >= UNCERTAINTY_MIN,
        DetectionEvent.confidence <= UNCERTAINTY_MAX
    ).count()
    new_annotations_count = get_new_annotations_count(db)
    threshold = get_env_with_fallback("RETRAIN_THRESHOLD", 10, int)
    return {
        "pending_count": pending_count,
        "new_annotations_count": new_annotations_count,
        "retrain_threshold": threshold,
        "recommend_retrain": new_annotations_count >= threshold
    }

@app.get("/review/suggest/{s3_key:path}")
def get_ai_suggestions(s3_key: str, db: Session = Depends(get_db)):
    """Active Learning Auto-Suggest: Returns AI detection boxes and guessed species labels for canvas pre-population"""
    events = db.query(DetectionEvent).filter(DetectionEvent.s3_key == s3_key).all()
    suggestions = []
    if events:
        for evt in events:
            if evt.bbox:
                try:
                    box = json.loads(evt.bbox) if isinstance(evt.bbox, str) else evt.bbox
                    if isinstance(box[0], list):
                        box = box[0]
                    suggestions.append({
                        "species": evt.species,
                        "confidence": evt.confidence,
                        "bbox": box
                    })
                except Exception:
                    pass
    if not suggestions:
        suggestions.append({
            "species": "bear",
            "confidence": 0.70,
            "bbox": [100, 100, 300, 300]
        })
    return suggestions

@app.post("/review/submit")
def submit_human_review(request: MultiReviewSubmitRequest, db: Session = Depends(get_db)):
    """Submit human-verified ground truth annotations for multi-box bounding boxes"""
    if not request.annotations:
        raise HTTPException(status_code=400, detail="No annotations provided.")

    saved_records = []
    for item in request.annotations:
        annotation = HumanAnnotation(
            s3_key=request.s3_key,
            species=item.species.strip().lower() if item.species else "animal",
            bbox=json.dumps(item.bbox)
        )
        db.add(annotation)
        saved_records.append(annotation)
        HUMAN_ANNOTATIONS_COUNTER.inc()
    
    db.commit()
    print(f"✅ Saved {len(saved_records)} ground truth box(es) for s3_key='{request.s3_key}'")
    return {"status": "success", "count": len(saved_records)}

@app.get("/metrics")
def get_hitl_metrics(db: Session = Depends(get_db)):
    """Exposes Prometheus text format metrics for HITL microservice"""
    try:
        pending_cnt = db.query(DetectionEvent).filter(
            DetectionEvent.confidence >= UNCERTAINTY_MIN,
            DetectionEvent.confidence <= UNCERTAINTY_MAX
        ).count()
        UNCERTAIN_EVENTS_GAUGE.set(pending_cnt)
    except Exception:
        pass
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/review/upload")
async def upload_custom_image(file: UploadFile = File(...)):
    """Upload a new custom image into MinIO and enqueue for processing/annotation"""
    global storage, queue
    if not file:
        raise HTTPException(status_code=400, detail="No file uploaded")
    
    ext = os.path.splitext(file.filename)[1] or ".jpg"
    unique_id = uuid.uuid4().hex
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    s3_key = f"raw/{timestamp}_{unique_id}{ext}"
    
    try:
        if storage is None:
            storage = MinIOStorage()
        storage.upload_fileobj(file.file, s3_key)
        task = {
            "s3_key": s3_key,
            "timestamp": datetime.utcnow().isoformat()
        }
        if queue is None:
            queue = RedisQueueManager()
        queue.enqueue(task)
        return {"status": "success", "s3_key": s3_key}
    except Exception as e:
        print(f"❌ Custom image upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

@app.post("/retrain")
async def trigger_retrain(params: RetrainParamsRequest, background_tasks: BackgroundTasks):
    """Triggers automated model retraining run in background with hyperparameter inputs"""
    from Service.automated_retrain import run_automated_retraining, RETRAIN_PROGRESS
    if RETRAIN_PROGRESS.get("is_running"):
        return {"status": "already_running", "message": "Retraining is currently running."}

    hyperparams = {
        "epochs": params.epochs,
        "batch_size": params.batch_size,
        "lr0": params.lr0,
        "optimizer": params.optimizer
    }
    background_tasks.add_task(run_automated_retraining, hyperparams)
    return {
        "status": "retraining_triggered",
        "message": f"Retraining loop triggered with epochs={params.epochs}, batch={params.batch_size}, lr0={params.lr0}, optimizer={params.optimizer}."
    }

@app.get("/retrain/status")
def get_retrain_status():
    """Returns real-time progress percentage, epoch index, loss metrics, and live log updates"""
    from Service.automated_retrain import get_retrain_progress
    return get_retrain_progress()

@app.get("/image-proxy/{s3_key:path}")
def get_image_proxy(s3_key: str):
    """Proxy image bytes from MinIO storage or local disk fallbacks to browser"""
    global storage
    if storage is None:
        storage = MinIOStorage()

    raw_keys = [
        s3_key,
        s3_key.lstrip("/"),
        f"raw/{os.path.basename(s3_key)}",
        f"detections/{os.path.basename(s3_key)}",
        os.path.basename(s3_key)
    ]
    keys_to_try = []
    for k in raw_keys:
        if k not in keys_to_try:
            keys_to_try.append(k)

    for key in keys_to_try:
        try:
            response = storage.s3.get_object(Bucket=storage.bucket_name, Key=key)
            img_bytes = response['Body'].read()
            return Response(
                content=img_bytes, 
                media_type="image/jpeg",
                headers={
                    "Access-Control-Allow-Origin": "*",
                    "Cache-Control": "public, max-age=3600"
                }
            )
        except Exception:
            pass

    local_search_paths = [
        os.path.join("data/test/images", os.path.basename(s3_key)),
        os.path.join("data/valid/images", os.path.basename(s3_key)),
        os.path.join("data/train/images", os.path.basename(s3_key)),
        os.path.join("temp", os.path.basename(s3_key)),
    ]
    for lpath in local_search_paths:
        if os.path.exists(lpath):
            try:
                with open(lpath, "rb") as f:
                    img_bytes = f.read()
                return Response(
                    content=img_bytes,
                    media_type="image/jpeg",
                    headers={"Access-Control-Allow-Origin": "*"}
                )
            except Exception:
                pass

    raise HTTPException(status_code=404, detail=f"Image not found: {s3_key}")

@app.get("/", response_class=HTMLResponse)
def serve_hitl_ui():
    """Serves the complete interactive HTML/JS Canvas Multi-Box HITL Dashboard"""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🐾 WILDLIFE HITL ACTIVE LEARNING DASHBOARD</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-canvas: #F5F5F0;
            --bg-card: #FFFFFF;
            --border-black: #000000;
            --text-black: #111111;
            --text-muted: #555555;
            --accent-yellow: #FFE600;
            --accent-cyan: #00E5FF;
            --accent-red: #FF3344;
            --accent-green: #00E676;
            --shadow-sm: 3px 3px 0px #000000;
            --shadow-md: 5px 5px 0px #000000;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; border-radius: 0 !important; }

        body {
            font-family: 'Space Mono', monospace;
            background-color: var(--bg-canvas);
            color: var(--text-black);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            -webkit-font-smoothing: antialiased;
        }

        header {
            background: #FFFFFF;
            color: #000000;
            border-bottom: 3.5px solid #000000;
            padding: 1.2rem 2rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        header h1 {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.4rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: -0.5px;
            color: #000000;
            display: flex;
            align-items: center;
            gap: 0.6rem;
        }

        .header-subtitle {
            font-family: 'Space Mono', monospace;
            font-size: 0.78rem;
            color: var(--text-muted);
            margin-top: 0.25rem;
            font-weight: 400;
        }

        .retrain-warning-banner {
            background: var(--accent-yellow);
            border: 3px solid #000000;
            color: #000000;
            padding: 0.9rem 1.4rem;
            font-size: 0.85rem;
            font-weight: 700;
            text-transform: uppercase;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 1rem;
            margin: 1.2rem 2rem 0 2rem;
            box-shadow: var(--shadow-md);
        }

        .badge-counter {
            background: var(--accent-cyan);
            color: #000000;
            border: 2.5px solid #000000;
            padding: 0.45rem 0.9rem;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            box-shadow: var(--shadow-sm);
            white-space: nowrap;
        }

        main {
            flex: 1;
            display: grid;
            grid-template-columns: 310px 1fr 370px;
            gap: 1.5rem;
            padding: 1.5rem 2rem;
            width: 100%;
        }

        .panel {
            background-color: var(--bg-card);
            border: 3px solid #000000;
            padding: 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 1.2rem;
            box-shadow: var(--shadow-md);
        }

        .panel-header {
            background: #000000;
            color: #FFFFFF;
            border: 2.5px solid #000000;
            padding: 0.6rem 0.85rem;
            font-family: 'Space Grotesk', sans-serif;
            font-size: 0.95rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            box-shadow: var(--shadow-sm);
        }

        .panel-header.yellow {
            background: var(--accent-yellow);
            color: #000000;
        }

        .queue-list {
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
            overflow-y: auto;
            max-height: 52vh;
            padding-right: 0.2rem;
        }

        .queue-card {
            background-color: #FFFFFF;
            padding: 0.85rem;
            cursor: pointer;
            border: 2.5px solid #000000;
            box-shadow: var(--shadow-sm);
            transition: transform 0.1s ease, box-shadow 0.1s ease;
        }

        .queue-card:hover, .queue-card.active {
            background-color: var(--accent-yellow);
            transform: translate(-2px, -2px);
            box-shadow: 5px 5px 0px #000000;
        }

        .queue-card-info {
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            font-weight: 700;
            color: #000000;
            margin-top: 0.35rem;
        }

        .canvas-container {
            position: relative;
            background-color: #000000;
            border: 3.5px solid #000000;
            box-shadow: var(--shadow-md);
            display: flex;
            justify-content: center;
            align-items: center;
            overflow: hidden;
            min-height: 480px;
        }

        canvas {
            max-width: 100%;
            max-height: 65vh;
            cursor: crosshair;
        }

        .toolbar {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
        }

        .controls-group {
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
            margin-bottom: 0.4rem;
        }

        label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
            color: var(--text-black);
            letter-spacing: 0.5px;
        }
        
        input[type="text"], input[type="number"], select {
            width: 100%;
            padding: 0.6rem 0.75rem;
            border: 2.5px solid #000000;
            background-color: #FFFFFF;
            color: #000000;
            font-size: 0.85rem;
            font-weight: 700;
            font-family: 'Space Mono', monospace;
            box-shadow: var(--shadow-sm);
            outline: none;
        }

        input[type="range"] {
            width: 100%;
            height: 12px;
            background: #FFFFFF;
            border: 2.5px solid #000000;
            outline: none;
            accent-color: #000000;
            cursor: pointer;
            box-shadow: 2px 2px 0px #000000;
            margin-top: 0.2rem;
        }

        button {
            padding: 0.65rem 1rem;
            border: 2.5px solid #000000;
            font-weight: 700;
            font-size: 0.8rem;
            font-family: 'Space Mono', monospace;
            text-transform: uppercase;
            cursor: pointer;
            box-shadow: var(--shadow-sm);
            transition: transform 0.1s ease, box-shadow 0.1s ease;
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.4rem;
        }

        button:hover {
            transform: translate(-2px, -2px);
            box-shadow: 5px 5px 0px #000000;
        }

        button:active {
            transform: translate(2px, 2px);
            box-shadow: 1px 1px 0px #000000;
        }

        .btn-black { background-color: #000000; color: #FFFFFF; }
        .btn-yellow { background-color: var(--accent-yellow); color: #000000; }
        .btn-cyan { background-color: var(--accent-cyan); color: #000000; }
        .btn-red { background-color: var(--accent-red); color: #FFFFFF; }
        .btn-green { background-color: var(--accent-green); color: #000000; }
        .btn-white { background-color: #FFFFFF; color: #000000; }

        .upload-dropzone {
            border: 2.5px dashed #000000;
            background-color: #FFFFFF;
            padding: 0.9rem;
            text-align: center;
            cursor: pointer;
            font-size: 0.82rem;
            color: #000000;
            font-weight: 700;
            text-transform: uppercase;
            box-shadow: var(--shadow-sm);
            transition: background-color 0.1s ease;
        }
        .upload-dropzone:hover {
            background-color: var(--accent-cyan);
        }

        .box-item {
            background-color: #FFFFFF;
            border: 2.5px solid #000000;
            padding: 0.5rem 0.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 0.8rem;
            font-weight: 700;
            cursor: pointer;
            box-shadow: 2px 2px 0px #000000;
        }
        .box-item.selected {
            background-color: var(--accent-yellow);
            box-shadow: var(--shadow-sm);
        }

        .hyperparams-container {
            border-top: 3px solid #000000;
            padding-top: 1rem;
            margin-top: 0.5rem;
        }

        .hyperparams-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.85rem;
            margin-bottom: 0.85rem;
        }

        .progress-bar-container {
            width: 100%;
            background-color: #FFFFFF;
            border: 2.5px solid #000000;
            height: 20px;
            overflow: hidden;
            margin-top: 0.5rem;
            box-shadow: var(--shadow-sm);
        }
        .progress-bar-fill {
            height: 100%;
            background: var(--accent-green);
            width: 0%;
            transition: width 0.3s ease;
        }

        .log-box {
            background: #000000;
            color: var(--accent-green);
            border: 2.5px solid #000000;
            height: 120px;
            padding: 0.65rem;
            font-family: 'Space Mono', monospace;
            font-size: 0.76rem;
            overflow-y: auto;
            box-shadow: var(--shadow-sm);
        }

        .status-banner {
            padding: 0.65rem 0.85rem;
            border: 2.5px solid #000000;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            box-shadow: var(--shadow-sm);
            display: none;
        }
        .status-success { background-color: var(--accent-green); color: #000000; }
        .status-info { background-color: var(--accent-cyan); color: #000000; }
    </style>
</head>
<body>

    <header>
        <div>
            <h1>🐾 WILDLIFE HITL ACTIVE LEARNING</h1>
            <div class="header-subtitle">Multi-Box Canvas Editor | AI Auto-Suggest | Hyperparameter Tuning | DVC Versioning (Port 8001)</div>
        </div>
        <div>
            <div id="newLabelsBadge" class="badge-counter">🏷️ LABELED SINCE RETRAIN: 0 / 10</div>
        </div>
    </header>

    <!-- Threshold Warning Banner -->
    <div id="retrainWarningBanner" class="retrain-warning-banner" style="display: none;">
        <span>⚠️ <strong>RETRAINING RECOMMENDED!</strong> YOU HAVE SAVED <span id="warningCount">0</span> NEW GROUND TRUTH LABELS (THRESHOLD: <span id="warningThreshold">10</span>). CONFIGURE HYPERPARAMETERS BELOW AND TRIGGER MODEL RETRAINING WHEN READY.</span>
    </div>

    <main>
        <!-- Left Panel: Review Queue & Upload -->
        <div class="panel">
            <div class="panel-header yellow">
                <span>UNCERTAIN DETECTIONS QUEUE</span>
                <button id="refreshQueueBtn" class="btn-white" style="padding: 0.2rem 0.5rem; font-size: 0.75rem;">🔄 REFRESH</button>
            </div>
            <div class="queue-list" id="queueList">
                <p style="color: var(--text-muted); text-align: center; padding: 1rem 0;">LOADING QUEUE...</p>
            </div>
            
            <div class="upload-dropzone" onclick="document.getElementById('customUploadInput').click();">
                📤 UPLOAD CUSTOM IMAGE
                <input type="file" id="customUploadInput" style="display: none;" accept="image/*" onchange="uploadImage(this.files[0])">
            </div>
        </div>

        <!-- Middle Panel: Canvas Editor -->
        <div class="panel">
            <div class="panel-header">
                <span id="canvasTitle">SELECT AN IMAGE FROM QUEUE</span>
                <span id="aiBadge" style="font-size: 0.78rem; color: var(--accent-yellow); font-weight: 700;"></span>
            </div>

            <div class="toolbar">
                <button class="btn-cyan" onclick="addBox()">➕ ADD BOX</button>
                <button class="btn-red" onclick="deleteSelectedBox()">🗑️ DELETE BOX</button>
                <button class="btn-green" onclick="reloadAISuggestions()">🤖 AI AUTO-SUGGEST</button>
                <button class="btn-white" onclick="clearAllBoxes()">🧹 CLEAR ALL</button>
            </div>

            <div class="canvas-container" id="canvasContainer">
                <canvas id="annotationCanvas"></canvas>
            </div>

            <div style="font-size: 0.75rem; color: var(--text-black); font-weight: 700; text-align: center; text-transform: uppercase; background: #FFFFFF; border: 2.5px solid #000000; padding: 0.5rem; box-shadow: var(--shadow-sm);">
                💡 Drag to draw box | Click box to move | Drag 8 handles to resize | Press 'Delete' key to remove
            </div>
        </div>

        <!-- Right Panel: Ground Truth & Hyperparameter Tuning -->
        <div class="panel">
            <div class="panel-header yellow">
                <span>GROUND TRUTH VERIFICATION</span>
            </div>

            <div id="statusBanner" class="status-banner"></div>

            <div class="controls-group">
                <label>SPECIES LABEL FOR SELECTED BOX</label>
                <input type="text" id="speciesInput" placeholder="e.g. bear, wolf, rabbit, tiger" list="speciesSuggestions" oninput="updateSelectedBoxSpecies()">
                <datalist id="speciesSuggestions">
                    <option value="bear"></option>
                    <option value="wolf"></option>
                    <option value="rabbit"></option>
                    <option value="tiger"></option>
                    <option value="elephant"></option>
                    <option value="deer"></option>
                    <option value="fox"></option>
                </datalist>
            </div>

            <div class="controls-group">
                <label>BOXES ON IMAGE (<span id="boxCountDisplay">0</span>)</label>
                <div id="boxListContainer" style="display: flex; flex-direction: column; gap: 0.4rem; max-height: 90px; overflow-y: auto;">
                    <p style="font-size: 0.78rem; color: var(--text-muted);">No boxes created</p>
                </div>
            </div>

            <button class="btn-green" id="saveGroundTruthBtn" onclick="submitAnnotation()" style="width: 100%;">
                💾 SAVE GROUND TRUTH BOX(ES)
            </button>

            <!-- Hyperparameter Tuning Controls -->
            <div class="hyperparams-container">
                <div class="panel-header" style="font-size: 0.85rem; padding: 0.45rem 0.65rem; margin-bottom: 0.8rem;">
                    🎛️ HYPERPARAMETER TUNING
                </div>
                
                <div class="hyperparams-grid">
                    <div class="controls-group">
                        <label>EPOCHS: <span id="epochsVal" style="font-weight: 700; color: #000000; background: var(--accent-yellow); padding: 0.1rem 0.35rem; border: 1.5px solid #000000;">10</span></label>
                        <input type="range" id="epochsInput" min="1" max="50" step="1" value="10" oninput="document.getElementById('epochsVal').innerText = this.value">
                    </div>
                    <div class="controls-group">
                        <label>BATCH SIZE</label>
                        <select id="batchInput">
                            <option value="4">4</option>
                            <option value="8" selected>8</option>
                            <option value="16">16</option>
                            <option value="32">32</option>
                        </select>
                    </div>
                </div>

                <div class="hyperparams-grid">
                    <div class="controls-group">
                        <label>LEARNING RATE (LR0)</label>
                        <select id="lrInput">
                            <option value="0.01" selected>0.01</option>
                            <option value="0.001">0.001</option>
                            <option value="0.0001">0.0001</option>
                        </select>
                    </div>
                    <div class="controls-group">
                        <label>OPTIMIZER</label>
                        <select id="optInput">
                            <option value="AdamW" selected>AdamW</option>
                            <option value="SGD">SGD</option>
                            <option value="Adam">Adam</option>
                        </select>
                    </div>
                </div>

                <button class="btn-yellow" id="retrainBtn" onclick="triggerRetrain()" style="width: 100%;">
                    🚀 TRIGGER MODEL RETRAINING (WITH DVC TRACKING)
                </button>
            </div>

            <!-- Real-Time Retraining Progress Bar & Log Terminal -->
            <div style="border-top: 3px solid #000000; padding-top: 0.8rem; margin-top: 0.4rem;">
                <div style="display: flex; justify-content: space-between; font-size: 0.78rem; font-weight: 700; text-transform: uppercase;">
                    <span id="retrainStatusLabel">Status: Idle</span>
                    <span id="retrainEpochLabel" style="background: var(--accent-cyan); padding: 0.1rem 0.4rem; border: 1.5px solid #000000;">Epoch -/-</span>
                </div>
                
                <div class="progress-bar-container">
                    <div id="retrainProgressFill" class="progress-bar-fill"></div>
                </div>

                <div class="log-box" id="retrainLogTerminal" style="margin-top: 0.6rem;">
                    [SYSTEM] Ready for training execution.
                </div>
            </div>
        </div>
    </main>
                    <span id="retrainEpochLabel" style="font-family: 'JetBrains Mono', monospace; font-weight: 600; color: var(--accent-cyan);">Epoch -/-</span>
                </div>
                
                <div class="progress-bar-container">
                    <div id="retrainProgressFill" class="progress-bar-fill"></div>
                </div>

                <div class="log-box" id="retrainLogTerminal" style="margin-top: 0.5rem;">
                    [SYSTEM] Ready for training execution.
                </div>
            </div>
        </div>
    </main>

    <script>
        let currentEvent = null;
        let canvas = document.getElementById('annotationCanvas');
        let ctx = canvas.getContext('2d');
        let image = new Image();
        
        // Multi-Box Canvas State
        let boxes = []; // Array of { x1, y1, x2, y2, species }
        let selectedIndex = -1;
        let dragMode = 'none'; // 'none' | 'create' | 'move' | 'resize'
        let resizeHandle = ''; // 'nw'|'ne'|'sw'|'se'|'n'|'s'|'e'|'w'
        let startX = 0, startY = 0;
        let initialBox = null;
        const HANDLE_SIZE = 8;

        async function fetchReviewStats() {
            try {
                const res = await fetch('/review/stats');
                const stats = await res.json();

                const badge = document.getElementById('newLabelsBadge');
                badge.innerText = `🏷️ Labeled since retrain: ${stats.new_annotations_count} / ${stats.retrain_threshold}`;

                const banner = document.getElementById('retrainWarningBanner');
                if (stats.recommend_retrain) {
                    banner.style.display = 'flex';
                    document.getElementById('warningCount').innerText = stats.new_annotations_count;
                    document.getElementById('warningThreshold').innerText = stats.retrain_threshold;
                } else {
                    banner.style.display = 'none';
                }
            } catch (err) {
                console.error("Stats load error:", err);
            }
        }

        async function fetchPendingQueue() {
            try {
                fetchReviewStats();
                const res = await fetch('/review/pending');
                const events = await res.json();
                const queueList = document.getElementById('queueList');
                queueList.innerHTML = '';

                if (events.length === 0) {
                    queueList.innerHTML = '<p style="color: var(--text-secondary); text-align: center;">No uncertain items in queue.</p>';
                    return;
                }

                events.forEach(evt => {
                    const card = document.createElement('div');
                    card.className = `queue-card ${currentEvent && currentEvent.id === evt.id ? 'active' : ''}`;
                    card.onclick = () => selectEvent(evt);

                    const confPct = (evt.confidence * 100).toFixed(1);
                    card.innerHTML = `
                        <div style="font-weight: 600;">${evt.species}</div>
                        <div class="queue-card-info">
                            <span>Conf: ${confPct}%</span>
                            <span>ID: ${evt.id}</span>
                        </div>
                    `;
                    queueList.appendChild(card);
                });
            } catch (err) {
                console.error('Queue load error:', err);
            }
        }

        async function selectEvent(evt) {
            currentEvent = evt;
            document.getElementById('canvasTitle').innerText = `Editing: ${evt.s3_key}`;
            
            const newImg = new Image();
            newImg.onload = async () => {
                image = newImg;
                canvas.width = newImg.naturalWidth || newImg.width || 640;
                canvas.height = newImg.naturalHeight || newImg.height || 480;
                
                // Fetch Active Learning AI Auto-Suggestions
                await reloadAISuggestions();
            };
            newImg.onerror = (err) => {
                showStatus("Error loading image from storage", "info");
            };
            newImg.src = `/image-proxy/${evt.s3_key}`;
        }

        async function reloadAISuggestions() {
            if (!currentEvent) return;
            try {
                document.getElementById('aiBadge').innerText = "🤖 Fetching AI auto-suggestions...";
                const res = await fetch(`/review/suggest/${currentEvent.s3_key}`);
                const suggestions = await res.json();
                
                boxes = [];
                suggestions.forEach(s => {
                    const [x1, y1, x2, y2] = s.bbox;
                    boxes.push({
                        x1: Math.round(x1),
                        y1: Math.round(y1),
                        x2: Math.round(x2),
                        y2: Math.round(y2),
                        species: s.species || currentEvent.species || 'animal'
                    });
                });
                selectedIndex = boxes.length > 0 ? 0 : -1;
                document.getElementById('aiBadge').innerText = `🤖 Auto-suggested ${boxes.length} box(es)`;
                drawCanvas();
                updateBoxListUI();
            } catch (err) {
                console.error("AI suggestion error:", err);
            }
        }

        function drawCanvas() {
            if (!image || !image.complete || image.naturalWidth === 0) return;
            ctx.clearRect(0, 0, canvas.width, canvas.height);
            ctx.drawImage(image, 0, 0, canvas.width, canvas.height);

            boxes.forEach((b, idx) => {
                const isSelected = idx === selectedIndex;
                const strokeColor = isSelected ? '#06b6d4' : '#10b981';
                
                ctx.strokeStyle = strokeColor;
                ctx.lineWidth = isSelected ? 4 : 2.5;
                ctx.strokeRect(b.x1, b.y1, b.x2 - b.x1, b.y2 - b.y1);

                // Label tag
                ctx.fillStyle = strokeColor;
                ctx.font = 'bold 16px Inter, sans-serif';
                ctx.fillText(`${idx + 1}. ${b.species}`, b.x1, Math.max(20, b.y1 - 6));

                // 8-point resize handles if selected
                if (isSelected) {
                    drawResizeHandles(b);
                }
            });
        }

        function drawResizeHandles(b) {
            ctx.fillStyle = '#06b6d4';
            ctx.strokeStyle = '#ffffff';
            ctx.lineWidth = 1.5;

            const handles = getHandleCoords(b);
            for (let h in handles) {
                const pt = handles[h];
                ctx.fillRect(pt.x - HANDLE_SIZE / 2, pt.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
                ctx.strokeRect(pt.x - HANDLE_SIZE / 2, pt.y - HANDLE_SIZE / 2, HANDLE_SIZE, HANDLE_SIZE);
            }
        }

        function getHandleCoords(b) {
            const mx = (b.x1 + b.x2) / 2;
            const my = (b.y1 + b.y2) / 2;
            return {
                nw: { x: b.x1, y: b.y1 },
                ne: { x: b.x2, y: b.y1 },
                sw: { x: b.x1, y: b.y2 },
                se: { x: b.x2, y: b.y2 },
                n:  { x: mx,   y: b.y1 },
                s:  { x: mx,   y: b.y2 },
                w:  { x: b.x1, y: my   },
                e:  { x: b.x2, y: my   }
            };
        }

        function getHandleAt(x, y, b) {
            const handles = getHandleCoords(b);
            for (let h in handles) {
                const pt = handles[h];
                if (Math.abs(x - pt.x) <= HANDLE_SIZE && Math.abs(y - pt.y) <= HANDLE_SIZE) {
                    return h;
                }
            }
            return null;
        }

        function getBoxIndexAt(x, y) {
            for (let i = boxes.length - 1; i >= 0; i--) {
                const b = boxes[i];
                if (x >= b.x1 && x <= b.x2 && y >= b.y1 && y <= b.y2) {
                    return i;
                }
            }
            return -1;
        }

        // Canvas Mouse Event Handlers
        canvas.onmousedown = (e) => {
            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;

            startX = (e.clientX - rect.left) * scaleX;
            startY = (e.clientY - rect.top) * scaleY;

            // Check if clicking a handle on selected box
            if (selectedIndex >= 0) {
                const h = getHandleAt(startX, startY, boxes[selectedIndex]);
                if (h) {
                    dragMode = 'resize';
                    resizeHandle = h;
                    initialBox = { ...boxes[selectedIndex] };
                    return;
                }
            }

            // Check if clicking inside an existing box
            const hitIndex = getBoxIndexAt(startX, startY);
            if (hitIndex >= 0) {
                selectedIndex = hitIndex;
                dragMode = 'move';
                initialBox = { ...boxes[selectedIndex] };
                drawCanvas();
                updateBoxListUI();
                return;
            }

            // Otherwise, start creating a new box
            dragMode = 'create';
            const defaultSpecies = document.getElementById('speciesInput').value.trim() || 'animal';
            boxes.push({ x1: startX, y1: startY, x2: startX + 5, y2: startY + 5, species: defaultSpecies });
            selectedIndex = boxes.length - 1;
            drawCanvas();
            updateBoxListUI();
        };

        canvas.onmousemove = (e) => {
            if (dragMode === 'none') return;

            const rect = canvas.getBoundingClientRect();
            const scaleX = canvas.width / rect.width;
            const scaleY = canvas.height / rect.height;

            const currX = (e.clientX - rect.left) * scaleX;
            const currY = (e.clientY - rect.top) * scaleY;

            const dx = currX - startX;
            const dy = currY - startY;

            const b = boxes[selectedIndex];

            if (dragMode === 'create') {
                b.x1 = Math.round(Math.min(startX, currX));
                b.y1 = Math.round(Math.min(startY, currY));
                b.x2 = Math.round(Math.max(startX, currX));
                b.y2 = Math.round(Math.max(startY, currY));
            } else if (dragMode === 'move') {
                b.x1 = Math.round(initialBox.x1 + dx);
                b.y1 = Math.round(initialBox.y1 + dy);
                b.x2 = Math.round(initialBox.x2 + dx);
                b.y2 = Math.round(initialBox.y2 + dy);
            } else if (dragMode === 'resize') {
                if (resizeHandle.includes('w')) b.x1 = Math.round(Math.min(initialBox.x1 + dx, initialBox.x2 - 10));
                if (resizeHandle.includes('e')) b.x2 = Math.round(Math.max(initialBox.x2 + dx, initialBox.x1 + 10));
                if (resizeHandle.includes('n')) b.y1 = Math.round(Math.min(initialBox.y1 + dy, initialBox.y2 - 10));
                if (resizeHandle.includes('s')) b.y2 = Math.round(Math.max(initialBox.y2 + dy, initialBox.y1 + 10));
            }

            drawCanvas();
        };

        canvas.onmouseup = () => {
            dragMode = 'none';
            updateBoxListUI();
        };

        window.onkeydown = (e) => {
            if (e.key === 'Delete' || e.key === 'Backspace') {
                if (document.activeElement.tagName !== 'INPUT') {
                    deleteSelectedBox();
                }
            }
        };

        function addBox() {
            const defaultSpecies = document.getElementById('speciesInput').value.trim() || 'animal';
            const w = canvas.width || 640;
            const h = canvas.height || 480;
            boxes.push({ x1: 100, y1: 100, x2: 300, y2: 300, species: defaultSpecies });
            selectedIndex = boxes.length - 1;
            drawCanvas();
            updateBoxListUI();
        }

        function deleteSelectedBox() {
            if (selectedIndex >= 0 && selectedIndex < boxes.length) {
                boxes.splice(selectedIndex, 1);
                selectedIndex = boxes.length > 0 ? boxes.length - 1 : -1;
                drawCanvas();
                updateBoxListUI();
            }
        }

        function clearAllBoxes() {
            boxes = [];
            selectedIndex = -1;
            drawCanvas();
            updateBoxListUI();
        }

        function updateSelectedBoxSpecies() {
            const speciesVal = document.getElementById('speciesInput').value.trim();
            if (selectedIndex >= 0 && selectedIndex < boxes.length) {
                boxes[selectedIndex].species = speciesVal || 'animal';
                drawCanvas();
                updateBoxListUI();
            }
        }

        function updateBoxListUI() {
            const container = document.getElementById('boxListContainer');
            document.getElementById('boxCountDisplay').innerText = boxes.length;
            container.innerHTML = '';

            if (boxes.length === 0) {
                container.innerHTML = '<p style="font-size: 0.8rem; color: var(--text-secondary);">No boxes created</p>';
                return;
            }

            boxes.forEach((b, idx) => {
                const item = document.createElement('div');
                item.className = `box-item ${idx === selectedIndex ? 'selected' : ''}`;
                item.onclick = () => {
                    selectedIndex = idx;
                    document.getElementById('speciesInput').value = b.species;
                    drawCanvas();
                    updateBoxListUI();
                };
                item.innerHTML = `
                    <span><strong>#${idx + 1}</strong> ${b.species}</span>
                    <span style="font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: var(--text-secondary);">[${b.x1}, ${b.y1}, ${b.x2}, ${b.y2}]</span>
                `;
                container.appendChild(item);
            });

            if (selectedIndex >= 0 && boxes[selectedIndex]) {
                document.getElementById('speciesInput').value = boxes[selectedIndex].species;
            }
        }

        async function submitAnnotation() {
            if (!currentEvent) {
                showStatus('Select an image from queue first.', 'info');
                return;
            }
            if (boxes.length === 0) {
                showStatus('Draw at least one bounding box before saving.', 'info');
                return;
            }

            const payload = {
                s3_key: currentEvent.s3_key,
                annotations: boxes.map(b => ({
                    species: b.species,
                    bbox: [b.x1, b.y1, b.x2, b.y2]
                }))
            };

            try {
                const res = await fetch('/review/submit', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                const data = await res.json();
                if (data.status === 'success') {
                    showStatus(`✅ Saved ${data.count} ground truth box(es)!`, 'success');
                    fetchPendingQueue();
                }
            } catch (err) {
                showStatus(`❌ Error saving annotation: ${err}`, 'info');
            }
        }

        async function uploadImage(file) {
            if (!file) return;
            const formData = new FormData();
            formData.append('file', file);

            try {
                showStatus('Uploading custom image...', 'info');
                const res = await fetch('/review/upload', { method: 'POST', body: formData });
                const data = await res.json();
                if (data.status === 'success') {
                    showStatus(`✅ Uploaded ${file.name} to MinIO!`, 'success');
                    setTimeout(fetchPendingQueue, 1500);
                }
            } catch (err) {
                showStatus(`❌ Upload failed: ${err}`, 'info');
            }
        }

        // Hyperparameter Tuning & Retraining Progress Polling
        async function triggerRetrain() {
            const epochs = parseInt(document.getElementById('epochsInput').value);
            const batch_size = parseInt(document.getElementById('batchInput').value);
            const lr0 = parseFloat(document.getElementById('lrInput').value);
            const optimizer = document.getElementById('optInput').value;

            try {
                showStatus('🚀 Retraining loop triggered with hyperparameter inputs...', 'info');
                const res = await fetch('/retrain', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ epochs, batch_size, lr0, optimizer })
                });
                const data = await res.json();
                showStatus(`✅ ${data.message}`, 'success');
                startRetrainPolling();
            } catch (err) {
                showStatus(`❌ Trigger retrain failed: ${err}`, 'info');
            }
        }

        let pollInterval = null;
        function startRetrainPolling() {
            if (pollInterval) clearInterval(pollInterval);
            pollInterval = setInterval(pollRetrainStatus, 1000);
        }

        async function pollRetrainStatus() {
            try {
                const res = await fetch('/retrain/status');
                const data = await res.json();

                document.getElementById('retrainStatusLabel').innerText = `Status: ${data.status_msg || 'Idle'}`;
                document.getElementById('retrainEpochLabel').innerText = `Epoch ${data.current_epoch}/${data.total_epochs}`;
                document.getElementById('retrainProgressFill').style.width = `${data.progress_pct}%`;

                const term = document.getElementById('retrainLogTerminal');
                term.innerHTML = '';
                (data.logs || []).forEach(l => {
                    const div = document.createElement('div');
                    div.innerText = l;
                    term.appendChild(div);
                });
                term.scrollTop = term.scrollHeight;

                if (!data.is_running && data.progress_pct >= 100) {
                    clearInterval(pollInterval);
                    fetchReviewStats();
                }
            } catch (err) {
                console.error("Poll retrain status error:", err);
            }
        }

        function showStatus(msg, type) {
            const banner = document.getElementById('statusBanner');
            banner.innerText = msg;
            banner.className = `status-banner status-${type}`;
            banner.style.display = 'block';
            setTimeout(() => { banner.style.display = 'none'; }, 4000);
        }

        document.getElementById('refreshQueueBtn').onclick = fetchPendingQueue;

        // Initial load
        fetchPendingQueue();
        startRetrainPolling();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Service.hitl_app:app", host="0.0.0.0", port=8001, reload=True)
