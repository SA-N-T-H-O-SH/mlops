import os
import cv2
import json
import time
from datetime import datetime
from ultralytics import YOLO

from Service.db import SessionLocal, DetectionEvent
from Service.storage import MinIOStorage
from Service.queue_manager import RedisQueueManager

class WildlifeWorker:
    def __init__(self):
        # Configuration parameters from Env Variables
        self.cooldown = int(os.getenv("ALERT_COOLDOWN", "30"))
        self.poll_interval = float(os.getenv("WORKER_POLL_INTERVAL", "0.1"))
        self.conf_threshold = float(os.getenv("CONFIDENCE_THRESHOLD", "0.5"))

        # Class IDs of the wildlife model (data/data.yaml) that trigger alerts:
        # fox, rabbit, moose, wolf, bear, elephant, leopard, tiger, wild_boar, monkey.
        # person (3), dog (11), cow (12) and goat (13) are detected but never alerted on.
        target_classes_str = os.getenv("Target_Classes", "0,1,2,4,5,6,7,8,9,10")
        self.target_classes = [int(x.strip()) for x in target_classes_str.split(",") if x.strip()]

        # Local file paths
        self.local_model_path = "models/wildlife_detector.pt"
        os.makedirs("models", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)
        os.makedirs("temp", exist_ok=True)

        # Ingestion components
        self.storage = MinIOStorage()
        self.queue = RedisQueueManager()

        # Initialize YOLO model
        self.model = None
        self.load_initial_model()

        # Track active weights timestamp to check for hot-loading updates
        self.last_model_check = 0
        self.check_model_interval = 30  # seconds

        # Alert tracking
        self.last_alert_time = 0

        print("🤖 Wildlife Inference Worker Initialized.")
        print(f"🎯 Target classes: {[self.model.names[c] for c in self.target_classes]}")

    def load_initial_model(self):
        """Loads the trained wildlife model. Stock COCO weights use different class IDs,
        so never fall back to them silently."""
        if not os.path.exists(self.local_model_path):
            raise FileNotFoundError(
                f"Wildlife model not found at {self.local_model_path}. Train it with train.py first."
            )
        print(f"🔄 Loading local canonical model weights from {self.local_model_path}")
        self.model = YOLO(self.local_model_path)
        self.check_target_classes(self.model)

    def check_target_classes(self, model):
        """Fail fast if the target class IDs don't exist in the model (e.g. COCO IDs)"""
        missing = [c for c in self.target_classes if c not in model.names]
        if missing:
            raise ValueError(f"Target_Classes {missing} not in model classes {model.names}")

    def check_for_updated_model(self):
        """Checks MinIO for models/latest.pt and hot-reloads if updated"""
        current_time = time.time()
        if current_time - self.last_model_check < self.check_model_interval:
            return

        self.last_model_check = current_time

        try:
            # Check if models/latest.pt exists in MinIO
            bucket = self.storage.bucket_name
            # Head the object to check metadata / existence
            self.storage.s3.head_object(Bucket=bucket, Key="models/latest.pt")

            # If exists, download and replace local canonical model
            print("🆕 New model weights found in MinIO! Hot-downloading and reloading...")
            self.storage.download_file("models/latest.pt", self.local_model_path)

            # Reload YOLO on the fly without system downtime
            new_model = YOLO(self.local_model_path)
            self.check_target_classes(new_model)
            self.model = new_model
            print("🚀 Model hot-loaded successfully!")

            # Remove latest.pt from MinIO so we don't reload it again next check
            self.storage.s3.delete_object(Bucket=bucket, Key="models/latest.pt")
            print("🧼 Cleaned up update checkpoint in MinIO.")

        except Exception:
            # Object does not exist, which is the normal state (no update triggered)
            pass

    def process_task(self, task):
        s3_key = task.get("s3_key")
        ingest_time = task.get("timestamp")

        print(f"\n📥 Processing image: {s3_key} (Ingested at: {ingest_time})")

        # Download image from MinIO
        local_filename = f"temp/{os.path.basename(s3_key)}"
        downloaded_path = self.storage.download_file(s3_key, local_filename)
        if not downloaded_path:
            print("❌ Download failed, skipping task.")
            return

        # Read frame using OpenCV
        frame = cv2.imread(downloaded_path)
        if frame is None:
            print("❌ OpenCV failed to read image, skipping task.")
            try:
                os.remove(local_filename)
            except OSError:
                pass
            return

        # Run inference (only wildlife classes, weak guesses dropped)
        results = self.model(frame, conf=self.conf_threshold, classes=self.target_classes, verbose=False)

        # Variables to record detections
        session = SessionLocal()
        detections_to_save = []

        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue

            for box in boxes:
                # Coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = self.model.names[cls]

                detections_to_save.append({
                    "species": class_name,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "alert_triggered": True  # only wildlife classes reach here
                })

        # Any wild animal is an intrusion; upload one annotated alert image per cooldown window
        if detections_to_save and time.time() - self.last_alert_time > self.cooldown:
            self.last_alert_time = time.time()
            species = sorted({d["species"] for d in detections_to_save})
            print(f"⚠️ Wildlife Intrusion Alert: {', '.join(species)} detected!")

            # Draw detections
            for det in detections_to_save:
                bx = det["bbox"]
                label = f"{det['species'].replace('_', ' ').upper()} {det['confidence']:.0%}"
                cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), (0, 0, 255), 2)
                cv2.putText(frame, label, (bx[0], max(bx[1] - 8, 15)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            # Save alert image locally and upload to MinIO
            timestamp_str = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
            alert_filename = f"outputs/alert_{timestamp_str}_{os.path.basename(s3_key)}"
            cv2.imwrite(alert_filename, frame)

            alert_s3_key = f"alerts/{timestamp_str}_{os.path.basename(s3_key)}"
            self.storage.upload_file(alert_filename, alert_s3_key)
            print(f"💾 Alert image uploaded: s3://{self.storage.bucket_name}/{alert_s3_key}")

            try:
                os.remove(alert_filename)
            except OSError:
                pass

        # Write detections database logs
        try:
            for det in detections_to_save:
                event = DetectionEvent(
                    s3_key=s3_key,
                    species=det["species"],
                    confidence=det["confidence"],
                    bbox=json.dumps(det["bbox"]),
                    alert_triggered=det["alert_triggered"]
                )
                session.add(event)
            session.commit()
            print(f"💾 Logged {len(detections_to_save)} detections to database.")
        except Exception as db_err:
            session.rollback()
            print(f"❌ Database error: {db_err}")
        finally:
            session.close()

        # Clean up temporary downloaded file
        try:
            os.remove(local_filename)
        except OSError:
            pass

    def run(self):
        print("🔌 Starting worker execution loop. Monitoring queue...")
        while True:
            # Check for new model weights
            self.check_for_updated_model()

            # Pull next task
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
