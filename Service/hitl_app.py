"""
Wildlife Console (hitl-service): password-protected web app with
  * /alerts    current wildlife alerts from the database (acknowledge them)
  * /annotate  human-in-the-loop review of uncertain detections (ground truth for retraining + online metrics)
  * /models    model registry: choose / roll back the production model, launch and follow retraining jobs
Stateless: all state lives in PostgreSQL and object storage, so it runs with several replicas.
"""
import os
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional

# Ensure root workspace directory is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

# Force UTF-8 encoding on stdout/stderr to prevent Windows cp1252 UnicodeEncodeError on emojis
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

import json

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from Service import auth
from Service.config_utils import get_env_list, get_env_with_fallback
from Service.db import (Alert, DetectionEvent, EvaluationResult, HumanAnnotation, RetrainJob, SessionLocal, get_db,
                        get_new_annotations_count, init_db)
from Service.evaluation import evaluate_frame, online_performance
from Service.model_registry import DEFAULT_PARAMS, ModelRegistry, expected_class_names
from Service.queue_manager import RedisQueueManager
from Service.storage import MinIOStorage

# ---- metrics ------------------------------------------------------------------------------
HUMAN_ANNOTATIONS_COUNTER = Counter("human_annotations_total", "Human ground truth boxes submitted")
REVIEWED_FRAMES_COUNTER = Counter("hitl_reviewed_frames_total", "Frames reviewed by humans")
ALERT_ACKS = Counter("wildlife_alert_acknowledgements_total", "Alerts acknowledged in the console")
UNCERTAIN_EVENTS_GAUGE = Gauge("uncertain_events_pending", "Uncertain frames waiting for human review")
ACTIVE_ALERTS_GAUGE = Gauge("wildlife_alerts_active", "Unacknowledged wildlife alerts")
ALERTS_24H_GAUGE = Gauge("wildlife_alerts_last_24h", "Wildlife alerts raised in the last 24 hours")
NEW_LABELS_GAUGE = Gauge("hitl_labels_since_retrain", "Human labels not yet used for training")
ONLINE_METRIC = Gauge("model_online_metric", "Model quality vs. human ground truth over EVAL_WINDOW_HOURS",
                      ["model_version", "metric"])
ONLINE_SPECIES_METRIC = Gauge("model_online_species_metric", "Per-species quality vs. human ground truth "
                              "(production model)", ["species", "metric"])
RETRAIN_QUEUE_GAUGE = Gauge("retrain_jobs_active", "Retraining jobs queued or running", ["status"])

app = FastAPI(
    title="Wildlife Console",
    description="Alerts, human-in-the-loop review and model management for the wildlife detection platform",
    version="3.0.0",
)
app.middleware("http")(auth.auth_middleware)

TEMPLATES = Path(__file__).resolve().parent / "templates"
UNCERTAINTY_MIN = get_env_with_fallback("UNCERTAINTY_MIN", 0.60, float)
UNCERTAINTY_MAX = get_env_with_fallback("UNCERTAINTY_MAX", 0.75, float)
RETRAIN_THRESHOLD = get_env_with_fallback("RETRAIN_THRESHOLD", 50, int)
EVAL_WINDOW_HOURS = get_env_with_fallback("EVAL_WINDOW_HOURS", 168, int)
IMAGE_PREFIXES = ("raw/", "alerts/", "detections/")

storage = None
queue = None
registry = None


@app.on_event("startup")
def startup_event():
    global storage, queue, registry
    init_db()
    storage = MinIOStorage()
    registry = ModelRegistry(storage)
    queue = RedisQueueManager()


def target_class_ids():
    env = get_env_list("Target_Classes", "")
    return [int(x) for x in env] if env else [0, 1, 2, 4, 5, 6, 7, 8, 9, 10]


# ---- pages --------------------------------------------------------------------------------

def render(name, request: Request):
    html = (TEMPLATES / name).read_text(encoding="utf-8")
    nav = (TEMPLATES / "_nav.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("{{NAV}}", nav).replace("{{USER}}", auth.current_user(request)))


@app.get("/login", response_class=HTMLResponse)
def login_page():
    return HTMLResponse((TEMPLATES / "login.html").read_text(encoding="utf-8"))


@app.post("/login")
def login(username: str = Form(...), password: str = Form(...), next: str = Form("/alerts")):
    if not auth.check_credentials(username, password):
        time.sleep(1)  # slow down password guessing
        return RedirectResponse("/login?error=1", status_code=303)
    target = next if next.startswith("/") and not next.startswith("//") else "/alerts"
    return auth.set_session_cookie(RedirectResponse(target, status_code=303), username)


@app.get("/logout")
def logout():
    response = RedirectResponse("/login", status_code=303)
    response.delete_cookie(auth.COOKIE_NAME)
    return response


@app.get("/")
def index():
    return RedirectResponse("/alerts", status_code=303)


@app.get("/alerts", response_class=HTMLResponse)
def alerts_page(request: Request):
    return render("alerts.html", request)


@app.get("/annotate", response_class=HTMLResponse)
def annotate_page(request: Request):
    return render("annotate.html", request)


@app.get("/models", response_class=HTMLResponse)
def models_page(request: Request):
    return render("models.html", request)


@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "hitl-service", "timestamp": datetime.utcnow().isoformat()}


@app.get("/ready")
def readiness_check(db: Session = Depends(get_db)):
    try:
        db.execute(text("SELECT 1"))
        return {"status": "ready"}
    except Exception as e:
        return Response(json.dumps({"status": "not_ready", "error": str(e)}), status_code=503,
                        media_type="application/json")


# ---- alerts API ---------------------------------------------------------------------------

@app.get("/api/alerts")
def list_alerts(status: str = "active", species: Optional[str] = None, camera: Optional[str] = None,
                limit: int = 60, db: Session = Depends(get_db)):
    query = db.query(Alert)
    if status in ("active", "acknowledged"):
        query = query.filter(Alert.status == status)
    if species:
        query = query.filter(Alert.species.contains(species))
    if camera:
        query = query.filter(Alert.camera_id == camera)
    return [a.to_dict() for a in query.order_by(Alert.created_at.desc()).limit(min(limit, 500)).all()]


@app.get("/api/alerts/summary")
def alerts_summary(db: Session = Depends(get_db)):
    since = datetime.utcnow() - timedelta(hours=24)
    by_species = {}
    for species_csv, in db.query(Alert.species).filter(Alert.created_at >= since).all():
        for sp in (species_csv or "").split(","):
            if sp:
                by_species[sp] = by_species.get(sp, 0) + 1
    cameras = db.query(Alert.camera_id, func.count(Alert.id)).filter(Alert.created_at >= since) \
        .group_by(Alert.camera_id).all()
    latest = db.query(Alert).order_by(Alert.created_at.desc()).first()
    return {
        "active": db.query(Alert).filter(Alert.status == "active").count(),
        "last_24h": db.query(Alert).filter(Alert.created_at >= since).count(),
        "by_species_24h": dict(sorted(by_species.items(), key=lambda kv: -kv[1])),
        "by_camera_24h": {c or "unknown": n for c, n in cameras},
        "latest_at": latest.created_at.isoformat() if latest else None,
    }


@app.post("/api/alerts/{alert_id}/ack")
def acknowledge_alert(alert_id: int, request: Request, db: Session = Depends(get_db)):
    alert = db.get(Alert, alert_id)
    if not alert:
        raise HTTPException(404, "Alert not found")
    if alert.status != "acknowledged":
        alert.status, alert.acknowledged_at = "acknowledged", datetime.utcnow()
        alert.acknowledged_by = auth.current_user(request)
        db.commit()
        ALERT_ACKS.inc()
    return alert.to_dict()


@app.post("/api/alerts/ack-all")
def acknowledge_all(request: Request, db: Session = Depends(get_db)):
    count = db.query(Alert).filter(Alert.status == "active").update(
        {"status": "acknowledged", "acknowledged_at": datetime.utcnow(),
         "acknowledged_by": auth.current_user(request)}, synchronize_session=False)
    db.commit()
    ALERT_ACKS.inc(count)
    return {"acknowledged": count}


# ---- review (HITL) API --------------------------------------------------------------------

class AnnotationItem(BaseModel):
    species: str
    bbox: List[float]  # [x1, y1, x2, y2] in pixels


class MultiReviewSubmitRequest(BaseModel):
    s3_key: str
    annotations: List[AnnotationItem]


def _pending_query(db):
    reviewed = db.query(HumanAnnotation.s3_key)
    return db.query(DetectionEvent).filter(
        DetectionEvent.confidence >= UNCERTAINTY_MIN,
        DetectionEvent.confidence <= UNCERTAINTY_MAX,
        # only the current class set (old detections from the 7-class model can't be labelled)
        DetectionEvent.species.in_(expected_class_names()),
        ~DetectionEvent.s3_key.in_(reviewed),
    )


@app.get("/api/classes")
def get_classes():
    names = expected_class_names()
    targets = target_class_ids()
    return {"names": names, "alert_classes": [names[i] for i in targets if i < len(names)]}


@app.get("/review/pending")
def get_pending_reviews(db: Session = Depends(get_db)):
    """Uncertain detections not reviewed yet, one entry per frame (lowest confidence first)"""
    seen, frames = set(), []
    for event in _pending_query(db).order_by(DetectionEvent.timestamp.desc()).limit(300).all():
        if event.s3_key not in seen:
            seen.add(event.s3_key)
            frames.append(event.to_dict())
        if len(frames) >= 30:
            break
    return frames


@app.get("/review/stats")
def get_review_stats(db: Session = Depends(get_db)):
    pending = _pending_query(db).with_entities(func.count(func.distinct(DetectionEvent.s3_key))).scalar() or 0
    new_labels = get_new_annotations_count(db)
    return {"pending_count": pending, "new_annotations_count": new_labels,
            "retrain_threshold": RETRAIN_THRESHOLD, "recommend_retrain": new_labels >= RETRAIN_THRESHOLD}


@app.get("/review/suggest/{s3_key:path}")
def get_ai_suggestions(s3_key: str, db: Session = Depends(get_db)):
    """The model's boxes for this frame, to pre-fill the canvas"""
    suggestions = []
    for evt in db.query(DetectionEvent).filter(DetectionEvent.s3_key == s3_key).all():
        try:
            box = json.loads(evt.bbox) if isinstance(evt.bbox, str) else evt.bbox
            suggestions.append({"species": evt.species, "confidence": evt.confidence, "bbox": box[:4]})
        except Exception:
            pass
    return suggestions


@app.post("/review/submit")
def submit_human_review(request_body: MultiReviewSubmitRequest, request: Request, db: Session = Depends(get_db)):
    """Saves ground truth for a frame (replacing earlier labels) and scores the model against it"""
    names = expected_class_names()
    unknown = sorted({a.species for a in request_body.annotations if a.species.strip().lower() not in names})
    if unknown:
        raise HTTPException(400, f"Unknown species {unknown}. Valid: {names}")

    db.query(HumanAnnotation).filter(HumanAnnotation.s3_key == request_body.s3_key).delete()
    ground_truth = []
    for item in request_body.annotations:
        species = item.species.strip().lower()
        db.add(HumanAnnotation(s3_key=request_body.s3_key, species=species, bbox=json.dumps(item.bbox[:4]),
                               annotator=auth.current_user(request)))
        ground_truth.append((species, item.bbox[:4]))
        HUMAN_ANNOTATIONS_COUNTER.inc()
    # An empty list is valid ground truth ("no animal here"): every model box becomes a false positive
    counts = evaluate_frame(db, request_body.s3_key, ground_truth)
    db.commit()
    REVIEWED_FRAMES_COUNTER.inc()
    return {"status": "success", "count": len(ground_truth), "evaluation": counts}


@app.post("/review/upload")
def upload_custom_image(file: UploadFile = File(...)):
    """Upload an image: it goes through inference like a camera frame and can then be reviewed"""
    ext = (os.path.splitext(file.filename or "")[1] or ".jpg").lower()
    now = datetime.utcnow()
    s3_key = f"raw/{now.strftime('%Y%m%d')}/{now.strftime('%H%M%S')}_{uuid.uuid4().hex}{ext}"
    data = file.file.read()
    if not data:
        raise HTTPException(400, "Empty file")
    storage.put_bytes(data, s3_key, content_type=file.content_type or "image/jpeg")
    queue.enqueue({"s3_key": s3_key, "camera_id": "manual-upload", "timestamp": now.isoformat(),
                   "ingested_at": time.time()})
    return {"status": "success", "s3_key": s3_key}


@app.get("/image-proxy/{s3_key:path}")
def get_image_proxy(s3_key: str):
    if not s3_key.startswith(IMAGE_PREFIXES) or ".." in s3_key:
        raise HTTPException(404, "Image not found")
    try:
        body, content_type = storage.open_stream(s3_key)
    except Exception:
        raise HTTPException(404, f"Image not found: {s3_key}")
    return Response(content=body.read(), media_type=content_type,
                    headers={"Cache-Control": "private, max-age=3600"})


# ---- models & retraining API --------------------------------------------------------------

class RetrainRequest(BaseModel):
    base_model: str = "auto"  # auto | registry version (the 14 classes are fixed, see data/data.yaml)
    epochs: int = Field(DEFAULT_PARAMS["epochs"], ge=1, le=300)
    batch_size: int = Field(DEFAULT_PARAMS["batch_size"], ge=1, le=128)
    lr0: float = Field(DEFAULT_PARAMS["lr0"], gt=0, le=0.1)
    optimizer: str = DEFAULT_PARAMS["optimizer"]
    imgsz: int = Field(DEFAULT_PARAMS["imgsz"], ge=320, le=1280)
    patience: int = Field(DEFAULT_PARAMS["patience"], ge=1, le=100)
    freeze: int = Field(DEFAULT_PARAMS["freeze"], ge=0, le=22)
    replay_max_images: int = Field(DEFAULT_PARAMS["replay_max_images"], ge=0, le=100000)
    auto_promote: bool = True


class PromoteRequest(BaseModel):
    reason: str = ""


@app.get("/api/models")
def list_models():
    return {"production": registry.get_production(), "versions": registry.list_versions(),
            "defaults": DEFAULT_PARAMS}


@app.post("/api/models/{version}/promote")
def promote_model(version: str, body: PromoteRequest, request: Request):
    try:
        pointer = registry.promote(version, promoted_by=auth.current_user(request),
                                   reason=body.reason or "manual promotion from console")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"status": "promoted", "production": pointer,
            "message": f"Workers switch to {version} within their MODEL_POLL_INTERVAL."}


@app.post("/api/retrain")
def create_retrain_job(body: RetrainRequest, request: Request, db: Session = Depends(get_db)):
    active = db.query(RetrainJob).filter(RetrainJob.status.in_(["queued", "running"])).first()
    if active:
        raise HTTPException(409, f"Job #{active.id} is already {active.status}")
    if body.base_model != "auto":
        meta = registry.get(body.base_model)
        if not meta:
            raise HTTPException(400, f"Unknown base model {body.base_model}")
        if meta.get("class_names") != expected_class_names():
            raise HTTPException(400, f"Model {body.base_model} does not have the fixed 14 classes")
    params = body.dict(exclude={"base_model", "auto_promote"})
    job = RetrainJob(trigger="manual", requested_by=auth.current_user(request), base_model=body.base_model,
                     params_json=json.dumps(params), auto_promote=body.auto_promote, status_msg="Queued")
    db.add(job)
    db.commit()
    return job.to_dict()


@app.get("/api/retrain/jobs")
def list_retrain_jobs(limit: int = 20, db: Session = Depends(get_db)):
    jobs = db.query(RetrainJob).order_by(RetrainJob.created_at.desc()).limit(min(limit, 100)).all()
    return [j.to_dict() for j in jobs]


@app.get("/api/retrain/jobs/{job_id}")
def get_retrain_job(job_id: int, db: Session = Depends(get_db)):
    job = db.get(RetrainJob, job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job.to_dict()


@app.post("/api/retrain/jobs/{job_id}/cancel")
def cancel_retrain_job(job_id: int, db: Session = Depends(get_db)):
    job = db.get(RetrainJob, job_id)
    if not job or job.status not in ("queued", "running"):
        raise HTTPException(400, "Only queued or running jobs can be cancelled")
    job.cancel_requested = True
    if job.status == "queued":
        job.status, job.finished_at, job.status_msg = "cancelled", datetime.utcnow(), "Cancelled before start"
    db.commit()
    return job.to_dict()


@app.get("/api/performance")
def get_performance(db: Session = Depends(get_db)):
    production = (registry.get_production() or {}).get("version")
    return {
        "window_hours": EVAL_WINDOW_HOURS,
        "production_version": production,
        "production": online_performance(db, model_version=production, hours=EVAL_WINDOW_HOURS),
        "by_species": online_performance(db, model_version=production, hours=EVAL_WINDOW_HOURS,
                                         group_by_species=True),
        "new_labels": get_new_annotations_count(db),
        "retrain_threshold": RETRAIN_THRESHOLD,
    }


# ---- Prometheus -----------------------------------------------------------------------------

@app.get("/metrics")
def get_hitl_metrics():
    """Database-derived gauges. Every replica reports the same values: use max() in Grafana."""
    db = SessionLocal()
    try:
        UNCERTAIN_EVENTS_GAUGE.set(
            _pending_query(db).with_entities(func.count(func.distinct(DetectionEvent.s3_key))).scalar() or 0)
        ACTIVE_ALERTS_GAUGE.set(db.query(Alert).filter(Alert.status == "active").count())
        ALERTS_24H_GAUGE.set(db.query(Alert).filter(
            Alert.created_at >= datetime.utcnow() - timedelta(hours=24)).count())
        NEW_LABELS_GAUGE.set(get_new_annotations_count(db))
        for status in ("queued", "running"):
            RETRAIN_QUEUE_GAUGE.labels(status=status).set(
                db.query(RetrainJob).filter(RetrainJob.status == status).count())

        ONLINE_METRIC.clear()
        versions = [v for (v,) in db.query(EvaluationResult.model_version).distinct().all() if v]
        for version in versions:
            perf = online_performance(db, model_version=version, hours=EVAL_WINDOW_HOURS)
            for metric in ("precision", "recall", "f1", "accuracy", "tp", "fp", "fn"):
                ONLINE_METRIC.labels(model_version=version, metric=metric).set(perf[metric])

        ONLINE_SPECIES_METRIC.clear()
        production = (registry.get_production() or {}).get("version") if registry else None
        for species, perf in online_performance(db, model_version=production, hours=EVAL_WINDOW_HOURS,
                                                group_by_species=True).items():
            for metric in ("precision", "recall", "f1"):
                ONLINE_SPECIES_METRIC.labels(species=species, metric=metric).set(perf[metric])
    except Exception as e:
        print(f"⚠️ Metrics query notice: {e}")
    finally:
        db.close()
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("Service.hitl_app:app", host="0.0.0.0", port=8001, reload=True)
