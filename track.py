"""
Wildlife Intrusion Detection - Object Tracking with DeepSORT
Tracks animals across frames and records their movement paths
"""

import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import json
import os
from datetime import datetime

# Note: For DeepSORT, install: pip install deep-sort-realtime
from deep_sort_realtime.deepsort_tracker import DeepSort

class WildlifeTracker:
    def __init__(self, config_path='config.yaml'):
        
        import yaml
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load YOLO model
        model_path = 'models/wildlife_detector.pt'
        if not os.path.exists(model_path):
            model_path = self.config['model']['name']
        if not os.path.exists(model_path):
            for custom_path in [
                'runs/detect/wildlife_detector/weights/best.pt',
                'runs/train/wildlife_detector/weights/best.pt',
                'runs/wildlife_detector/weights/best.pt',
            ]:
                if os.path.exists(custom_path):
                    model_path = custom_path
                    break
        
        self.model = YOLO(model_path)
        self.conf_threshold = self.config['model']['confidence_threshold']
        
        # Initialize DeepSORT tracker
        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            nms_max_overlap=0.5,
            max_cosine_distance=0.3,
            nn_budget=None,
            embedder='mobilenet',
            half=True,
            bgr=True,
            embedder_gpu=True,
            embedder_model_name='',
            embedder_wts=None,
            polygon=False,
            today=None
        )
        
        # Store tracking history
        self.track_history = defaultdict(list)  # track_id -> list of positions
        self.track_classes = {}  # track_id -> class_name
        self.path_log = []
        
        self.output_dir = 'outputs'
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("✅ Wildlife Tracker initialized with DeepSORT")
    
    def process_frame(self, frame):
        """Process frame with detection and tracking"""
        
        # Run YOLO detection
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        
        # Prepare detections for DeepSORT
        detections = []
        for r in results:
            if r.boxes is None:
                continue
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                
                # Format: [x1, y1, x2, y2, confidence, class]
                detections.append(([x1, y1, x2-x1, y2-y1], conf, cls))
        
        # Update tracker
        tracked_objects = self.tracker.update_tracks(detections, frame=frame)
        
        # Process tracked objects
        for track in tracked_objects:
            if not track.is_confirmed():
                continue
            
            track_id = track.track_id
            ltrb = track.to_ltrb()  # left, top, right, bottom
            x1, y1, x2, y2 = map(int, ltrb)
            cls = track.get_det_class()
            
            class_name = self.model.names[cls] if cls is not None else "unknown"
            self.track_classes[track_id] = class_name
            
            # Store track history
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            self.track_history[track_id].append((cx, cy, datetime.now().isoformat()))
            
            # Draw bounding box and track ID
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"ID:{track_id} {class_name}"
            cv2.putText(frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw tracking trail
            if len(self.track_history[track_id]) > 1:
                points = [(p[0], p[1]) for p in self.track_history[track_id]]
                for i in range(1, len(points)):
                    cv2.line(frame, points[i-1], points[i], (255, 0, 0), 2)
            
            # Log path data
            self.path_log.append({
                'track_id': track_id,
                'class': class_name,
                'x': cx,
                'y': cy,
                'timestamp': datetime.now().isoformat()
            })
        
        return frame, tracked_objects
    
    def save_path_data(self):
        """Save tracking data to JSON file"""
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{self.output_dir}/tracking_data_{timestamp}.json"
        
        # Compile summary per track
        summary = []
        for track_id, positions in self.track_history.items():
            summary.append({
                'track_id': track_id,
                'class': self.track_classes.get(track_id, 'unknown'),
                'positions': positions,
                'total_positions': len(positions)
            })
        
        with open(filename, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"📊 Tracking data saved: {filename}")
        return filename
    
    def run(self, source=0):
        """Run tracking on video source"""
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            print(f"❌ Error: Cannot open {source}")
            return
        
        print(f"🎥 Starting tracking on source: {source}")
        print("Press 'q' to quit, 's' to save tracking data")
        
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            
            # Process every 2nd frame for better performance
            if frame_count % 2 == 0:
                continue
            
            processed_frame, tracked = self.process_frame(frame)
            
            # Display info
            cv2.putText(processed_frame, f"Active tracks: {len(tracked)}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(processed_frame, "Press 'q' to quit, 's' to save", 
                       (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Wildlife Tracking', processed_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                self.save_path_data()
        
        cap.release()
        cv2.destroyAllWindows()
        
        # Auto-save on exit
        self.save_path_data()
        print("✅ Tracking stopped")

if __name__ == '__main__':
    tracker = WildlifeTracker()
    tracker.run(source=0)