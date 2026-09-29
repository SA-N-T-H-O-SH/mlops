"""
Ingestion gateway: authenticates cameras, stores the raw frame in object storage and enqueues it
for the inference workers. Stateless (no database) so it scales horizontally behind the ALB.
"""
import os
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path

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

from fastapi import FastAPI, File, Header, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from Service.config_utils import get_env_list, get_env_with_fallback
from Service.queue_manager import RedisQueueManager
from Service.storage import MinIOStorage

# Prometheus Metrics
INGEST_COUNTER = Counter("frames_ingested_total", "Total frames ingested via Gateway", ["status"])
INGEST_LATENCY = Histogram("ingest_latency_seconds", "Latency of /ingest endpoint processing",
                           buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10))
INGEST_BYTES = Histogram("ingest_frame_bytes", "Size of ingested frames in bytes",
                         buckets=(1e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2.5e6, 5e6, 1e7))
REJECTED_FRAMES = Counter("ingest_rejected_frames_total", "Frames rejected by input validation", ["reason"])
MISSING_METADATA = Counter("ingest_missing_metadata_total", "Accepted frames with missing metadata", ["field"])
REDIS_QUEUE_GAUGE = Gauge("redis_queue_length", "Frames waiting for inference (stream backlog)")
QUEUE_PENDING_GAUGE = Gauge("queue_pending_frames", "Frames delivered to a worker but not yet acknowledged")
QUEUE_CONSUMERS_GAUGE = Gauge("queue_consumers", "Worker consumers registered on the frame stream")
DEAD_LETTER_GAUGE = Gauge("queue_dead_letter_frames", "Frames moved to the dead-letter stream")

app = FastAPI(
    title="Wildlife Intrusion Gateway",
    description="Asynchronous Ingestion Service for Wildlife Camera Stream Frames",
    version="2.0.0",
)

storage = None
queue = None

CAMERA_TOKENS = set(get_env_list("CAMERA_TOKENS", "cam_secret_token_default"))
MAX_UPLOAD_BYTES = get_env_with_fallback("MAX_UPLOAD_BYTES", 10 * 1024 * 1024, int)
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@app.on_event("startup")
def startup_event():
    global storage, queue
    storage = MinIOStorage()
    queue = RedisQueueManager()


@app.get("/health")
def health_check():
    """Liveness: the process is up"""
    return {"status": "healthy", "timestamp": datetime.utcnow().isoformat()}


@app.get("/ready")
def readiness_check():
    """Readiness: dependencies reachable (pod is taken out of the load balancer otherwise)"""
    problems = []
    try:
        storage.s3.head_bucket(Bucket=storage.bucket_name)
    except Exception as e:
        problems.append(f"storage: {e}")
    if queue is None or (queue.client is not None and not _redis_ok()):
        problems.append("queue: redis unreachable")
    if problems:
        return JSONResponse({"status": "not_ready", "problems": problems}, status_code=503)
    return {"status": "ready", "queue_backlog": queue.get_length()}


def _redis_ok():
    try:
        return queue.client.ping()
    except Exception:
        return False


def _reject(status_code, reason, detail):
    INGEST_COUNTER.labels(status=str(status_code)).inc()
    REJECTED_FRAMES.labels(reason=reason).inc()
    raise HTTPException(status_code=status_code, detail=detail)


# Sync endpoint on purpose: FastAPI runs it in a threadpool, so blocking boto3 calls
# don't stall the event loop under load.
@app.post("/ingest")
def ingest_image(
    file: UploadFile = File(...),
    x_camera_token: str = Header(None),
    x_camera_id: str = Header(None),
):
    start_time = time.perf_counter()

    if CAMERA_TOKENS and (not x_camera_token or x_camera_token not in CAMERA_TOKENS):
        _reject(401, "unauthorized", "Unauthorized: Invalid or missing camera token")

    ext = (os.path.splitext(file.filename or "")[1] or ".jpg").lower()
    if ext not in ALLOWED_EXTENSIONS:
        _reject(415, "unsupported_type", f"Unsupported file type '{ext}'")

    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not data:
        _reject(400, "empty_file", "Empty file uploaded")
    if len(data) > MAX_UPLOAD_BYTES:
        _reject(413, "too_large", f"Frame larger than {MAX_UPLOAD_BYTES} bytes")

    camera_id = (x_camera_id or "").strip()[:64]
    if not camera_id:
        MISSING_METADATA.labels(field="camera_id").inc()
        camera_id = "unknown"
    now = datetime.utcnow()
    s3_key = f"raw/{now.strftime('%Y%m%d')}/{now.strftime('%H%M%S')}_{uuid.uuid4().hex}{ext}"

    try:
        storage.put_bytes(data, s3_key, content_type=file.content_type or "image/jpeg")
        task = {
            "s3_key": s3_key,
            "camera_id": camera_id,
            "timestamp": now.isoformat(),
            "ingested_at": time.time(),
        }
        if not queue.enqueue(task):
            raise RuntimeError("queue unavailable")
    except Exception as e:
        INGEST_COUNTER.labels(status="500").inc()
        print(f"❌ Error during ingestion of {file.filename}: {e}")
        raise HTTPException(status_code=500, detail="Ingestion failed")

    INGEST_BYTES.observe(len(data))
    INGEST_LATENCY.observe(time.perf_counter() - start_time)
    INGEST_COUNTER.labels(status="200").inc()
    return {"status": "received", "s3_key": s3_key, "camera_id": camera_id,
            "message": "Image enqueued for inference worker successfully."}


@app.get("/metrics")
def get_metrics():
    """Prometheus scrape endpoint (cluster-internal; not routed through the public ingress)"""
    if queue is not None:
        stats = queue.get_stats()
        REDIS_QUEUE_GAUGE.set(stats["backlog"])
        QUEUE_PENDING_GAUGE.set(stats["pending"])
        QUEUE_CONSUMERS_GAUGE.set(stats["consumers"])
        DEAD_LETTER_GAUGE.set(stats["dead_letter"])
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
