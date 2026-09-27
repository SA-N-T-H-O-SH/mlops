import os
import sys
import cv2
import numpy as np
import json
import time
import yaml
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

from ultralytics import YOLO

from prometheus_client import Counter, Histogram

from Service.db import init_db, SessionLocal, DetectionEvent
from Service.storage import MinIOStorage
from Service.queue_manager import RedisQueueManager
from Service.config_utils import get_env_with_fallback

# Prometheus Metrics
INFERENCE_LATENCY = Histogram('model_inference_latency_seconds', 'YOLO model inference time per frame')
SPECIES_DETECTION_COUNTER = Counter('detections_by_species_total', 'Detections split by target species', ['species'])
UNCERTAIN_DETECTION_COUNTER = Counter('uncertain_detections_total', 'Detections in 60-75% uncertainty range')

class WildlifeWorker:
    def __init__(self, config_path="config.yaml"):
        init_db()
        # Load settings from root config.yaml if available
        self.config = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r") as f:
                    self.config = yaml.safe_load(f) or {}
                print(f"⚙️ Loaded configuration from {config_path}")
            except Exception as e:
                print(f"⚠️ Failed to parse {config_path}: {e}")
        else:
            print(f"[FALLBACK] Configuration file '{config_path}' not found. Using internal defaults.")

        # Configuration parameters
        model_cfg = self.config.get("model", {})
        def_conf = model_cfg.get("confidence_threshold", 0.3)
        def_iou = model_cfg.get("iou_threshold", 0.5)

        self.conf_threshold = get_env_with_fallback("CONFIDENCE_THRESHOLD", def_conf, float)
        self.iou_threshold = get_env_with_fallback("IOU_THRESHOLD", def_iou, float)
        self.poll_interval = get_env_with_fallback("WORKER_POLL_INTERVAL", 0.1, float)
        
        cfg_target_classes = self.config.get("target_classes", [0, 1, 2, 3, 4, 5, 6])
        target_classes_env = os.getenv("Target_Classes")
        if target_classes_env:
            print(f"[CONFIG] Target_Classes = '{target_classes_env}'")
            self.target_classes = [int(x.strip()) for x in target_classes_env.split(",") if x.strip()]
        else:
            print(f"[FALLBACK] Target_Classes not found in env. Using default fallback: {cfg_target_classes}")
            self.target_classes = cfg_target_classes

        # Local directories
        self.local_model_path = "models/wildlife_detector.pt"
        os.makedirs("models", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)
        os.makedirs("temp", exist_ok=True)

        # Ingestion and storage components
        self.storage = MinIOStorage()
        self.queue = RedisQueueManager()

        # Initialize YOLO model
        self.model = None
        self.load_initial_model()

        # Model update check interval
        self.last_model_check = 0
        self.check_model_interval = 30  # seconds

        print("🤖 Wildlife Inference Worker Initialized (Pure YOLO Mode).")
        print(f"🎯 Target class indices: {self.target_classes}")
        print(f"🎚️ Confidence threshold: {self.conf_threshold}, IoU threshold: {self.iou_threshold}")

    def load_initial_model(self):
        """
        Loads model weights by prioritizing MinIO storage first.
        If the model does not exist in MinIO or MinIO is unreachable,
        falls back to downloading a fresh base YOLOv8 model and uploads it to MinIO.
        """
        default_model_name = get_env_with_fallback("YOLO_MODEL_NAME", "yolov8n.pt")
        minio_object_key = "models/wildlife_detector.pt"
        model_loaded = False

        # 1. Try checking and downloading from MinIO first
        try:
            print(f"🔍 Checking MinIO storage for existing model: s3://{self.storage.bucket_name}/{minio_object_key}...")
            downloaded = self.storage.download_file(minio_object_key, self.local_model_path)
            if downloaded and os.path.exists(self.local_model_path):
                print(f"✅ Downloaded existing model weights from MinIO: {minio_object_key}")
                self.model = YOLO(self.local_model_path)
                model_loaded = True
        except Exception as minio_err:
            print(f"⚠️ MinIO model check notice: {minio_err}")

        # 2. Check local disk fallback if MinIO did not yield a model
        if not model_loaded:
            if os.path.exists(self.local_model_path):
                print(f"🔄 Loading existing local model weights from {self.local_model_path}")
                self.model = YOLO(self.local_model_path)
                model_loaded = True

        # 3. Fallback: Download base YOLOv8 model if missing in MinIO & local storage
        if not model_loaded:
            print(f"[FALLBACK] Model not found in MinIO or local storage. Downloading fresh base YOLO model: '{default_model_name}'...")
            self.model = YOLO(default_model_name)
            self.model.save(self.local_model_path)
            print(f"💾 Base model saved locally to {self.local_model_path}")
            
            # Seed/Upload initial base model to MinIO so MinIO now has the starting model
            try:
                print(f"📤 Seeding initial base model to MinIO: s3://{self.storage.bucket_name}/{minio_object_key}...")
                self.storage.upload_file(self.local_model_path, minio_object_key)
            except Exception as upload_err:
                print(f"⚠️ Notice: Could not seed initial base model to MinIO: {upload_err}")

    def check_for_updated_model(self):
        """Checks MinIO for updated model weights (models/latest.pt) and hot-reloads"""
        current_time = time.time()
        if current_time - self.last_model_check < self.check_model_interval:
            return

        self.last_model_check = current_time

        try:
            bucket = self.storage.bucket_name
            self.storage.s3.head_object(Bucket=bucket, Key="models/latest.pt")
            
            print("🆕 New model weights found in MinIO! Hot-downloading and reloading...")
            self.storage.download_file("models/latest.pt", self.local_model_path)
            self.model = YOLO(self.local_model_path)
            print("🚀 Model hot-loaded successfully!")

            # Cleanup update trigger
            self.storage.s3.delete_object(Bucket=bucket, Key="models/latest.pt")
        except Exception:
            pass

    def process_task(self, task):
        s3_key = task.get("s3_key")
        ingest_time = task.get("timestamp")

        print(f"\n📥 Processing image: {s3_key} (Ingested at: {ingest_time})")

        # Download frame from MinIO
        local_filename = f"temp/{os.path.basename(s3_key)}"
        downloaded_path = self.storage.download_file(s3_key, local_filename)
        if not downloaded_path:
            print("❌ Download failed, skipping task.")
            return

        # Read image using OpenCV
        frame = cv2.imread(downloaded_path)
        if frame is None:
            print("❌ OpenCV failed to read image, skipping task.")
            try:
                os.remove(local_filename)
            except OSError:
                pass
            return

        # Perform YOLO inference with Prometheus latency tracking
        start_inf = time.time()
        results = self.model(
            frame, 
            conf=self.conf_threshold, 
            iou=self.iou_threshold, 
            verbose=False
        )
        INFERENCE_LATENCY.observe(time.time() - start_inf)

        detections_to_save = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])

                if self.target_classes and cls not in self.target_classes:
                    continue

                class_name = self.model.names[cls] if hasattr(self.model, 'names') and cls in self.model.names else f"class_{cls}"

                # Prometheus telemetry
                SPECIES_DETECTION_COUNTER.labels(species=class_name).inc()
                if 0.60 <= conf <= 0.75:
                    UNCERTAIN_DETECTION_COUNTER.inc()

                detections_to_save.append({
                    "species": class_name,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)]
                })

                # Annotate bounding box on image
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{class_name} {conf:.2f}"
                cv2.putText(
                    frame, 
                    label, 
                    (x1, max(y1 - 10, 20)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 255, 0), 
                    2
                )

        # Save annotated image and log detections if objects detected
        if detections_to_save:
            species_list = [d["species"] for d in detections_to_save]
            print(f"🎯 Detections: {len(detections_to_save)} animal(s) found -> {species_list}")

            timestamp_str = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
            detection_filename = f"outputs/det_{timestamp_str}_{os.path.basename(s3_key)}"
            cv2.imwrite(detection_filename, frame)

            det_s3_key = f"detections/{timestamp_str}_{os.path.basename(s3_key)}"
            self.storage.upload_file(detection_filename, det_s3_key)

            try:
                os.remove(detection_filename)
            except OSError:
                pass

        # Write detections to SQLite/PostgreSQL database
        session = SessionLocal()
        try:
            for det in detections_to_save:
                event = DetectionEvent(
                    s3_key=s3_key,
                    species=det["species"],
                    confidence=det["confidence"],
                    bbox=json.dumps(det["bbox"]),
                    boundary_crossed=False
                )
                session.add(event)
            session.commit()
            print(f"💾 Logged {len(detections_to_save)} detection(s) to database.")
        except Exception as db_err:
            session.rollback()
            print(f"❌ Database error: {db_err}")
        finally:
            session.close()

        # Cleanup local downloaded frame
        try:
            os.remove(local_filename)
        except OSError:
            pass

    def run(self):
        print("🔌 Starting worker execution loop. Monitoring queue...")
        while True:
            self.check_for_updated_model()

            task = self.queue.dequeue(timeout=3)
            if task:
                try:
                    self.process_task(task)
                except Exception as task_err:
                    print(f"❌ Unexpected error processing task: {task_err}")

            time.sleep(self.poll_interval)

if __name__ == "__main__":
    worker = WildlifeWorker()
    worker.run()
