"""
Inference worker: consumes frames from the Redis stream, runs the production YOLO model,
stores detections, raises wildlife alerts and exports Prometheus metrics on WORKER_METRICS_PORT.

Scale it horizontally (HPA / KEDA): every replica joins the same consumer group, alert
cooldowns are shared through Redis, and the model is hot-reloaded from the registry.
"""
import os
import signal
import sys
import time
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

import json

import cv2
import numpy as np
import yaml
from prometheus_client import Counter, Gauge, Histogram, Info, start_http_server
from ultralytics import YOLO

from Service.config_utils import get_env_list, get_env_with_fallback
from Service.db import Alert, DetectionEvent, SessionLocal, init_db
from Service.model_registry import ModelRegistry, expected_class_names, model_class_names
from Service.queue_manager import CooldownLimiter, RedisQueueManager
from Service.storage import MinIOStorage

# ---- Prometheus metrics ----------------------------------------------------------------------
# System / operational
INFERENCE_LATENCY = Histogram("model_inference_latency_seconds", "YOLO model inference time per frame",
                              buckets=(0.01, 0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 2, 5))
END_TO_END_LATENCY = Histogram("frame_end_to_end_latency_seconds", "Time from ingestion to detections stored",
                               buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 30, 60, 120, 300))
FRAMES_PROCESSED = Counter("frames_processed_total", "Frames processed by workers", ["status"])
WORKER_BUSY = Gauge("worker_busy", "1 while this worker is processing a frame")
FRAMES_RECLAIMED = Counter("frames_reclaimed_total", "Frames re-delivered after a worker died mid-processing")
GPU_UTILIZATION = Gauge("worker_gpu_utilization_percent", "GPU utilization (only when a GPU is present)")
GPU_MEMORY_USED = Gauge("worker_gpu_memory_used_bytes", "GPU memory allocated by the model")

# Model output / drift
SPECIES_DETECTION_COUNTER = Counter("detections_by_species_total", "Detections split by species", ["species"])
DETECTION_CONFIDENCE = Histogram("detection_confidence", "Confidence of kept detections",
                                 buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0))
DETECTIONS_PER_FRAME = Histogram("detections_per_frame", "Number of detections per frame",
                                 buckets=(0, 1, 2, 3, 5, 8, 13, 20))
UNCERTAIN_DETECTION_COUNTER = Counter("uncertain_detections_total", "Detections in the human-review confidence range")
ALERTS_RAISED = Counter("wildlife_alerts_raised_total", "Wildlife alerts raised", ["species"])
ALERTS_SUPPRESSED = Counter("wildlife_alerts_suppressed_total", "Alerts suppressed by the cooldown window")
MODEL_INFO = Info("served_model", "Model version currently served by this worker")
MODEL_RELOADS = Counter("model_reloads_total", "Hot reloads of the production model", ["result"])

# Data quality
DATA_QUALITY_ISSUES = Counter("data_quality_issues_total", "Frames / predictions failing data quality checks", ["check"])
FRAME_BRIGHTNESS = Histogram("frame_brightness", "Mean pixel brightness of frames (0-255)",
                             buckets=(10, 25, 50, 75, 100, 125, 150, 175, 200, 225, 255))
FRAME_CONTRAST = Histogram("frame_contrast", "Pixel std-dev of frames (low = blank / covered lens)",
                           buckets=(2, 5, 10, 20, 30, 45, 60, 80, 100))
FRAME_RESOLUTION = Counter("frame_resolution_total", "Frames by resolution (unexpected changes = camera issue)", ["resolution"])
INVALID_PREDICTIONS = Counter("invalid_predictions_total", "Predictions with NaN/Inf or out-of-range values", ["field"])


class WildlifeWorker:
    def __init__(self, config_path="config.yaml"):
        init_db()
        self.config = {}
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                self.config = yaml.safe_load(f) or {}
            print(f"⚙️ Loaded configuration from {config_path}")
        else:
            print(f"[FALLBACK] Configuration file '{config_path}' not found. Using internal defaults.")

        model_cfg = self.config.get("model", {})
        self.conf_threshold = get_env_with_fallback("CONFIDENCE_THRESHOLD", model_cfg.get("confidence_threshold", 0.5), float)
        self.iou_threshold = get_env_with_fallback("IOU_THRESHOLD", model_cfg.get("iou_threshold", 0.5), float)
        self.unc_min = get_env_with_fallback("UNCERTAINTY_MIN", 0.60, float)
        self.unc_max = get_env_with_fallback("UNCERTAINTY_MAX", 0.75, float)
        self.model_poll_interval = get_env_with_fallback("MODEL_POLL_INTERVAL", 15, int)
        self.reclaim_interval = get_env_with_fallback("RECLAIM_INTERVAL", 30, int)
        self.min_brightness = get_env_with_fallback("DQ_MIN_BRIGHTNESS", 15, float)
        self.max_brightness = get_env_with_fallback("DQ_MAX_BRIGHTNESS", 245, float)
        self.min_contrast = get_env_with_fallback("DQ_MIN_CONTRAST", 5, float)
        self.device = get_env_with_fallback("INFERENCE_DEVICE", "cpu")

        # Wildlife classes that alert (fox, rabbit, moose, wolf, bear, elephant, leopard, tiger,
        # wild_boar, monkey). person (3), dog (11), cow (12), goat (13) are stored but never alert.
        env_targets = get_env_list("Target_Classes", "")
        self.target_classes = ([int(x) for x in env_targets] if env_targets
                               else list(self.config.get("target_classes", [0, 1, 2, 4, 5, 6, 7, 8, 9, 10])))
        self.expected_resolution = None

        self.storage = MinIOStorage()
        self.registry = ModelRegistry(self.storage)
        self.queue = RedisQueueManager()
        self.cooldown = CooldownLimiter(
            self.queue.client,
            get_env_with_fallback("ALERT_COOLDOWN", self.config.get("alert", {}).get("cooldown_seconds", 30), int))

        self.model = None
        self.model_version = None
        self.last_model_check = 0.0
        self.last_reclaim = 0.0
        self.running = True
        self.load_production_model(initial=True)

        print("🤖 Wildlife Inference Worker Initialized.")
        print(f"🎯 Alert classes: {[self.model.names[c] for c in self.target_classes]}")
        print(f"🎚️ Confidence threshold: {self.conf_threshold}, IoU threshold: {self.iou_threshold}")

    # ---- model lifecycle ---------------------------------------------------------------------

    def _validate(self, model):
        names = model_class_names(model)
        expected = expected_class_names()
        if names != expected:
            raise ValueError(f"Model classes {names} do not match data/data.yaml {expected}")
        missing = [c for c in self.target_classes if c >= len(names)]
        if missing:
            raise ValueError(f"Target_Classes {missing} not in model classes {names}")

    def load_production_model(self, initial=False):
        """Loads the version the registry marks as production. On the very first start with an
        empty registry, falls back to local weights (never to stock COCO weights: other class IDs)."""
        pointer = None
        try:
            pointer = self.registry.get_production()
        except Exception as e:
            print(f"⚠️ Registry unreachable: {e}")

        if pointer and pointer.get("version") != self.model_version:
            try:
                path = self.registry.download(pointer["version"])
                model = YOLO(path)
                self._validate(model)
                self.model, self.model_version = model, pointer["version"]
                MODEL_INFO.info({"version": self.model_version, "source": "registry"})
                MODEL_RELOADS.labels(result="success").inc()
                print(f"🚀 Serving model {self.model_version}")
            except Exception as e:
                MODEL_RELOADS.labels(result="failed").inc()
                print(f"❌ Could not load production model {pointer.get('version')}: {e}")
                if initial and self.model is None:
                    raise
            return

        if initial and self.model is None:
            local = get_env_with_fallback("LOCAL_MODEL_PATH", "LatestModel/wildlife_detector.pt")
            if not os.path.exists(local):
                raise FileNotFoundError(
                    "No production model in the registry and no local weights. Seed the registry with "
                    "`python Service/upload_model_to_minio.py LatestModel/wildlife_detector.pt`.")
            model = YOLO(local)
            self._validate(model)
            self.model, self.model_version = model, "local"
            MODEL_INFO.info({"version": "local", "source": local})
            print(f"[FALLBACK] Registry empty. Serving local weights: {local}")

    def maybe_reload_model(self):
        if time.time() - self.last_model_check >= self.model_poll_interval:
            self.last_model_check = time.time()
            self.load_production_model()

    # ---- data quality ------------------------------------------------------------------------

    def check_frame_quality(self, frame):
        h, w = frame.shape[:2]
        resolution = f"{w}x{h}"
        FRAME_RESOLUTION.labels(resolution=resolution).inc()
        if self.expected_resolution is None:
            self.expected_resolution = resolution
        elif resolution != self.expected_resolution:
            DATA_QUALITY_ISSUES.labels(check="resolution_changed").inc()
            self.expected_resolution = resolution

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        brightness, contrast = float(gray.mean()), float(gray.std())
        if not np.isfinite(brightness) or not np.isfinite(contrast):
            DATA_QUALITY_ISSUES.labels(check="nan_pixels").inc()
            return
        FRAME_BRIGHTNESS.observe(brightness)
        FRAME_CONTRAST.observe(contrast)
        if brightness < self.min_brightness:
            DATA_QUALITY_ISSUES.labels(check="too_dark").inc()
        elif brightness > self.max_brightness:
            DATA_QUALITY_ISSUES.labels(check="overexposed").inc()
        if contrast < self.min_contrast:
            DATA_QUALITY_ISSUES.labels(check="blank_frame").inc()

    def valid_prediction(self, box, conf, cls, w, h):
        if not np.all(np.isfinite(box)) or not np.isfinite(conf):
            INVALID_PREDICTIONS.labels(field="nan_or_inf").inc()
            return False
        if not 0.0 <= conf <= 1.0:
            INVALID_PREDICTIONS.labels(field="confidence_range").inc()
            return False
        if cls not in self.model.names:
            INVALID_PREDICTIONS.labels(field="unknown_class").inc()
            return False
        x1, y1, x2, y2 = box
        if x2 <= x1 or y2 <= y1 or x2 < 0 or y2 < 0 or x1 > w or y1 > h:
            INVALID_PREDICTIONS.labels(field="bbox_geometry").inc()
            return False
        return True

    def sample_gpu(self):
        try:
            import torch
            if torch.cuda.is_available():
                GPU_MEMORY_USED.set(torch.cuda.memory_allocated())
                GPU_UTILIZATION.set(torch.cuda.utilization())
        except Exception:
            pass

    # ---- processing --------------------------------------------------------------------------

    def process_task(self, task):
        s3_key = task.get("s3_key")
        camera_id = task.get("camera_id", "unknown")

        try:
            data = self.storage.get_bytes(s3_key)
        except Exception as e:
            FRAMES_PROCESSED.labels(status="download_failed").inc()
            raise RuntimeError(f"download failed for {s3_key}: {e}")

        frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None or frame.size == 0:
            # Permanent failure: retrying won't help, so report and let the task be acked
            DATA_QUALITY_ISSUES.labels(check="decode_failed").inc()
            FRAMES_PROCESSED.labels(status="decode_failed").inc()
            print(f"❌ Could not decode {s3_key}, skipping.")
            return

        self.check_frame_quality(frame)
        h, w = frame.shape[:2]

        start_inf = time.perf_counter()
        results = self.model(frame, conf=self.conf_threshold, iou=self.iou_threshold,
                             device=self.device, verbose=False)
        INFERENCE_LATENCY.observe(time.perf_counter() - start_inf)

        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                if not self.valid_prediction(xyxy, conf, cls, w, h):
                    continue
                x1, y1, x2, y2 = [int(v) for v in np.clip(xyxy, 0, [w, h, w, h])]
                species = self.model.names[cls]
                SPECIES_DETECTION_COUNTER.labels(species=species).inc()
                DETECTION_CONFIDENCE.observe(conf)
                if self.unc_min <= conf <= self.unc_max:
                    UNCERTAIN_DETECTION_COUNTER.inc()
                detections.append({"species": species, "class_id": cls, "confidence": conf,
                                   "bbox": [x1, y1, x2, y2], "alert": cls in self.target_classes})
        DETECTIONS_PER_FRAME.observe(len(detections))

        wildlife = [d for d in detections if d["alert"]]
        alert_species = sorted({d["species"] for d in wildlife if self.cooldown.allow(camera_id, d["species"])})
        if wildlife and not alert_species:
            ALERTS_SUPPRESSED.inc()

        session = SessionLocal()
        try:
            alert = None
            if alert_species:
                image_key = self.upload_alert_snapshot(frame, wildlife, s3_key)
                alert = Alert(camera_id=camera_id, s3_key=s3_key, image_key=image_key,
                              species=",".join(alert_species),
                              max_confidence=max(d["confidence"] for d in wildlife),
                              detection_count=len(wildlife), model_version=self.model_version)
                session.add(alert)
                session.flush()
                for sp in alert_species:
                    ALERTS_RAISED.labels(species=sp).inc()
                print(f"⚠️ Wildlife Intrusion Alert #{alert.id} on {camera_id}: {', '.join(alert_species)}")

            for d in detections:
                session.add(DetectionEvent(
                    s3_key=s3_key, camera_id=camera_id, species=d["species"], class_id=d["class_id"],
                    confidence=d["confidence"], bbox=json.dumps(d["bbox"]), alert_triggered=d["alert"],
                    model_version=self.model_version, alert_id=alert.id if alert and d["alert"] else None))
            session.commit()
        except Exception:
            session.rollback()
            FRAMES_PROCESSED.labels(status="db_error").inc()
            raise
        finally:
            session.close()

        ingested_at = task.get("ingested_at")
        if ingested_at:
            END_TO_END_LATENCY.observe(max(time.time() - float(ingested_at), 0))
        FRAMES_PROCESSED.labels(status="success").inc()

    def upload_alert_snapshot(self, frame, wildlife, s3_key):
        annotated = frame.copy()
        for d in wildlife:
            x1, y1, x2, y2 = d["bbox"]
            label = f"{d['species'].replace('_', ' ').upper()} {d['confidence']:.0%}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(annotated, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        ok, buf = cv2.imencode(".jpg", annotated)
        if not ok:
            return None
        key = f"alerts/{datetime.utcnow().strftime('%Y%m%d')}/{os.path.basename(s3_key).rsplit('.', 1)[0]}.jpg"
        try:
            return self.storage.put_bytes(buf.tobytes(), key, content_type="image/jpeg")
        except Exception as e:
            print(f"⚠️ Alert snapshot upload failed: {e}")
            return None

    def handle(self, message_id, task):
        WORKER_BUSY.set(1)
        try:
            self.process_task(task)
            self.queue.ack(message_id)
        except Exception as e:
            # Not acked: the stream re-delivers it (and dead-letters it after STREAM_MAX_DELIVERIES)
            FRAMES_PROCESSED.labels(status="error").inc()
            print(f"❌ Error processing {task.get('s3_key')}: {e}")
        finally:
            WORKER_BUSY.set(0)

    def stop(self, *_):
        print("🛑 Shutdown requested: finishing current frame...")
        self.running = False

    def run(self):
        port = get_env_with_fallback("WORKER_METRICS_PORT", 9100, int)
        start_http_server(port)
        print(f"📈 Worker metrics on :{port}/metrics")
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)

        print("🔌 Starting worker execution loop. Monitoring queue...")
        while self.running:
            self.maybe_reload_model()
            self.sample_gpu()

            if time.time() - self.last_reclaim >= self.reclaim_interval:
                self.last_reclaim = time.time()
                for message_id, task in self.queue.reclaim_stale():
                    FRAMES_RECLAIMED.inc()
                    self.handle(message_id, task)

            message_id, task = self.queue.dequeue(timeout=2)
            if task:
                self.handle(message_id, task)
        print("👋 Worker stopped cleanly.")


if __name__ == "__main__":
    WildlifeWorker().run()
