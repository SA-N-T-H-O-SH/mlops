import os
import cv2
import numpy as np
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
        self.cooldown = int(os.getenv("Boundary_Cooldown", "30"))
        self.poll_interval = float(os.getenv("WORKER_POLL_INTERVAL", "0.1"))
        
        target_classes_str = os.getenv("Target_Classes", "16,17,18,19,20,21,22,23,24,25")
        self.target_classes = [int(x.strip()) for x in target_classes_str.split(",") if x.strip()]
        
        self.x1 = int(os.getenv("Boundary_X1", "200"))
        self.y1 = int(os.getenv("Boundary_Y1", "200"))
        self.x2 = int(os.getenv("Boundary_X2", "440"))
        self.y2 = int(os.getenv("Boundary_Y2", "280"))
        
        self.boundary_points = np.array([[self.x1, self.y1], [self.x2, self.y2]], dtype=np.int32)
        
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
        print(f"🎯 Target classes (COCO indices): {self.target_classes}")
        print(f"📍 Boundary coordinate lines: ({self.x1}, {self.y1}) to ({self.x2}, {self.y2})")

    def load_initial_model(self):
        """Loads yolov8 model. Falls back to default if no custom weights are available."""
        model_name = os.getenv("YOLO_MODEL_NAME", "yolov8n.pt")
        
        # Attempt to load local canonical model first
        if os.path.exists(self.local_model_path):
            print(f"🔄 Loading local canonical model weights from {self.local_model_path}")
            self.model = YOLO(self.local_model_path)
        else:
            print(f"🔄 Canonical weights not found, initializing with default: {model_name}")
            self.model = YOLO(model_name)
            # Save it as canonical for future starts
            self.model.save(self.local_model_path)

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
            self.model = YOLO(self.local_model_path)
            print("🚀 Model hot-loaded successfully!")
            
            # Remove latest.pt from MinIO so we don't reload it again next check
            self.storage.s3.delete_object(Bucket=bucket, Key="models/latest.pt")
            print("🧼 Cleaned up update checkpoint in MinIO.")
            
        except Exception:
            # Object does not exist, which is the normal state (no update triggered)
            pass

    def is_crossing_boundary(self, cx, cy):
        """
        Check if an animal's centroid is near the virtual boundary.
        Uses line equation calculation: (y - y1)*(x2 - x1) - (x - x1)*(y2 - y1)
        """
        if self.x2 - self.x1 == 0:  # Vertical boundary line
            return abs(cx - self.x1) < 20
            
        # Line equation distance check (within 20 pixels threshold)
        side = (cy - self.y1) * (self.x2 - self.x1) - (cx - self.x1) * (self.y2 - self.y1)
        length = np.sqrt((self.x2 - self.x1)**2 + (self.y2 - self.y1)**2)
        distance = abs(side) / length
        
        return distance < 20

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
            
        # Run inference
        results = self.model(frame, verbose=False)
        
        # Variables to record detections
        session = SessionLocal()
        boundary_crossed = False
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
                
                # Check target classes filter
                if self.target_classes and cls not in self.target_classes:
                    continue
                
                # Calculate centroid
                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)
                
                # Check boundary crossing
                is_crossing = self.is_crossing_boundary(cx, cy)
                if is_crossing:
                    boundary_crossed = True
                
                detections_to_save.append({
                    "species": class_name,
                    "confidence": conf,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "boundary_crossed": is_crossing
                })
        
        # Draw bounding boxes and boundary on frame if boundary crossed
        if boundary_crossed:
            print(f"⚠️ Wildlife Intrusion Alert detected!")
            
            # Annotate frame
            # Red boundary line
            cv2.polylines(frame, [self.boundary_points], False, (0, 0, 255), 3)
            cv2.putText(frame, "VIRTUAL FENCE", (self.x1, self.y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Draw detections
            for det in detections_to_save:
                bx = det["bbox"]
                cls_name = det["species"]
                cf = det["confidence"]
                
                color = (0, 0, 255) if det["boundary_crossed"] else (0, 255, 0)
                cv2.rectangle(frame, (bx[0], bx[1]), (bx[2], bx[3]), color, 2)
                
                label = f"{cls_name} {cf:.2f}"
                if det["boundary_crossed"]:
                    label += " ⚠️ INTRUSION"
                    
                cv2.putText(frame, label, (bx[0], bx[1] - 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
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
                    boundary_crossed=det["boundary_crossed"]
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
