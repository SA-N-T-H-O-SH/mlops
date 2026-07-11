"""
Wildlife Intrusion Detection - Real-Time Detection with Boundary Crossing
Detects animals crossing a virtual boundary and triggers alerts
"""

import cv2
import numpy as np
from ultralytics import YOLO
import yaml
import time
from datetime import datetime
import os
from alert import send_alert

class WildlifeIntrusionDetector:
    def __init__(self, config_path='config.yaml'):
        """Initialize detector with configuration"""
        
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Load YOLO model
        model_path = 'models/wildlife_detector.pt'
        if not os.path.exists(model_path):
            model_path = self.config['model']['name']
        if not os.path.exists(model_path):
            # Try loading from runs if custom model exists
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
        self.iou_threshold = self.config['model']['iou_threshold']
        
        # Boundary coordinates (virtual fence)
        self.boundary = self.config['boundary']
        self.boundary_points = np.array([
            [self.boundary['x1'], self.boundary['y1']],
            [self.boundary['x2'], self.boundary['y2']]
        ], dtype=np.int32)
        
        # Target classes
        self.target_classes = self.config['target_classes']
        
        # Alert tracking
        self.last_alert_time = 0
        self.alert_cooldown = self.config['alert']['cooldown_seconds']
        self.detected_animals = {}  # track_id -> last_position
        
        # Output directory
        self.output_dir = 'outputs'
        os.makedirs(self.output_dir, exist_ok=True)
        
        print(f"✅ Detector initialized with model: {model_path}")
        print(f"📍 Boundary: {self.boundary}")
        print(f"🎯 Target classes: {self.target_classes}")
    
    def is_crossing_boundary(self, x1, y1, x2, y2):
        """
        Check if an animal's bounding box crosses the virtual boundary.
        Returns True if the animal's centroid crosses from one side to the other.
        """
        # Calculate centroid of bounding box
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Define boundary line: y = mx + b
        x1_b, y1_b = self.boundary['x1'], self.boundary['y1']
        x2_b, y2_b = self.boundary['x2'], self.boundary['y2']
        
        if x2_b - x1_b == 0:  # Vertical line
            return cx > x1_b  # Simple check for vertical boundary
        
        # Line equation: (y - y1) * (x2 - x1) - (x - x1) * (y2 - y1) = 0
        # Positive means one side, negative means the other
        side = (cy - y1_b) * (x2_b - x1_b) - (cx - x1_b) * (y2_b - y1_b)
        
        return abs(side) < 20  # Within 20 pixels of the boundary
    
    def process_frame(self, frame):
        """Process a single frame and detect intrusions"""
        
        # Run YOLO inference
        results = self.model(
            frame, 
            conf=self.conf_threshold, 
            iou=self.iou_threshold,
            verbose=False
        )
        
        # Draw boundary on frame
        cv2.polylines(frame, [self.boundary_points], False, (0, 0, 255), 2)
        cv2.putText(frame, "BOUNDARY", 
                   (self.boundary['x1'], self.boundary['y1'] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        detected = []
        current_time = time.time()
        
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
                
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                class_name = self.model.names[cls]
                
                # Filter by target classes (if specified)
                if self.target_classes and cls not in self.target_classes:
                    continue
                
                # Check if animal is crossing the boundary
                is_crossing = self.is_crossing_boundary(x1, y1, x2, y2)
                
                # Draw bounding box
                color = (0, 255, 0) if not is_crossing else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Draw label
                label = f"{class_name} {conf:.2f}"
                if is_crossing:
                    label += " ⚠️ CROSSING"
                    cv2.circle(frame, ((x1+x2)//2, (y1+y2)//2), 5, (0, 0, 255), -1)
                
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                
                # Trigger alert if crossing detected
                if is_crossing:
                    detected.append({
                        'class': class_name,
                        'confidence': conf,
                        'bbox': (x1, y1, x2, y2),
                        'timestamp': datetime.now().isoformat()
                    })
                    
                    # Send alert (with cooldown)
                    if current_time - self.last_alert_time > self.alert_cooldown:
                        self.last_alert_time = current_time
                        self.trigger_alert(class_name, conf, (x1, y1, x2, y2), frame)
        
        return frame, detected
    
    def trigger_alert(self, class_name, confidence, bbox, frame):
        """Trigger alert when an intrusion is detected"""
        
        print(f"\n🚨 ALERT: {class_name} detected crossing boundary!")
        print(f"   Confidence: {confidence:.2f}")
        print(f"   Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Save the frame with detection
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{self.output_dir}/intrusion_{timestamp}_{class_name}.jpg"
        cv2.imwrite(filename, frame)
        print(f"   📸 Image saved: {filename}")
        
        # Send alert via Twilio SMS
        if self.config['alert']['enabled']:
            send_alert(class_name, confidence, timestamp, filename)
    
    def run(self, source=0):
        """Run real-time detection on video source"""
        
        # Open video source
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print(f"❌ Error: Cannot open video source {source}")
            return
        
        print(f"🎥 Starting detection on source: {source}")
        print("Press 'q' to quit, 's' to save current frame")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Process frame
            processed_frame, detected = self.process_frame(frame)
            
            # Display FPS
            cv2.putText(processed_frame, f"Press 'q' to quit", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show the frame
            cv2.imshow('Wildlife Intrusion Detection', processed_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename = f"{self.output_dir}/capture_{timestamp}.jpg"
                cv2.imwrite(filename, processed_frame)
                print(f"📸 Frame saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("✅ Detection stopped")

if __name__ == '__main__':
    detector = WildlifeIntrusionDetector()
    
    # Use webcam (0) or video file path
    detector.run(source=0)  # Replace with video file path if needed