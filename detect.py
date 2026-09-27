"""
Wildlife Intrusion Detection - Real-Time Detection
Detects wild animals in the camera feed and triggers alerts
"""

import cv2
from ultralytics import YOLO
import yaml
import time
from datetime import datetime
import os
from collections import Counter
from alert import send_alert

# Box / label colour per animal (BGR)
ANIMAL_COLORS = {
    'fox': (0, 128, 255),     # orange
    'rabbit': (255, 200, 0),  # light blue
    'moose': (19, 69, 139),   # brown
    'wolf': (160, 160, 160),  # grey
    'bear': (0, 0, 255),      # red
    'elephant': (128, 0, 128),   # purple
    'leopard': (0, 215, 255),    # gold
    'tiger': (0, 69, 255),       # red-orange
    'wild_boar': (42, 42, 165),  # dark red
    'monkey': (0, 180, 0),       # green
}
BANNER_HEIGHT = 40

def draw_label(frame, text, x, y, color):
    """Draw text on a filled background just above (x, y)"""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
    y = max(y, BANNER_HEIGHT + th + base + 4)  # keep the label below the banner
    cv2.rectangle(frame, (x, y - th - base - 4), (x + tw + 6, y), color, -1)
    cv2.putText(frame, text, (x + 3, y - base - 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

def draw_banner(frame, text):
    """Draw a full-width alert banner across the top of the frame"""
    cv2.rectangle(frame, (0, 0), (frame.shape[1], BANNER_HEIGHT), (0, 0, 180), -1)
    cv2.putText(frame, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

class WildlifeIntrusionDetector:
    def __init__(self, config_path='config.yaml'):
        """Initialize detector with configuration"""

        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        # Load the custom wildlife model. Stock COCO weights (e.g. yolov8n.pt) use
        # different class IDs, so never fall back to them silently.
        model_path = None
        for custom_path in [
            'models/wildlife_detector.pt',
            'runs/train/wildlife_detector/weights/best.pt',
            'runs/detect/runs/train/wildlife_detector/weights/best.pt',
        ]:
            if os.path.exists(custom_path):
                model_path = custom_path
                break
        if model_path is None:
            raise FileNotFoundError(
                "Wildlife model not found. Train it first with: python train.py"
            )

        self.model = YOLO(model_path)
        self.conf_threshold = self.config['model']['confidence_threshold']
        self.iou_threshold = self.config['model']['iou_threshold']

        # Target classes (wildlife only)
        self.target_classes = self.config['target_classes']

        # Alert tracking
        self.last_alert_time = 0
        self.alert_cooldown = self.config['alert']['cooldown_seconds']

        # Output directory
        self.output_dir = 'outputs'
        os.makedirs(self.output_dir, exist_ok=True)

        print(f"✅ Detector initialized with model: {model_path}")
        print(f"🎯 Target classes: {[self.model.names[c] for c in self.target_classes]}")

    def process_frame(self, frame):
        """Process a single frame and detect wildlife"""

        # Run YOLO inference
        results = self.model(
            frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            classes=self.target_classes,
            verbose=False
        )

        detected = []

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

                detected.append({
                    'class': class_name,
                    'confidence': conf,
                    'bbox': (x1, y1, x2, y2),
                    'timestamp': datetime.now().isoformat()
                })

        # Banner listing every animal in the frame, e.g. "DETECTED: 2 WOLF, BEAR"
        if detected:
            counts = Counter(d['class'] for d in detected)
            names = ', '.join(f"{n} {c}" if n > 1 else c
                              for c, n in ((c.upper().replace('_', ' '), n) for c, n in counts.items()))
            draw_banner(frame, f"DETECTED: {names}")

        # Draw bounding boxes and animal name labels (after the banner so it never hides them)
        for d in detected:
            x1, y1, x2, y2 = d['bbox']
            color = ANIMAL_COLORS.get(d['class'], (0, 0, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, f"{d['class'].upper().replace('_', ' ')} {d['confidence']:.0%}", x1, y1, color)

        # Send one alert per frame for the most confident animal (with cooldown)
        if detected and time.time() - self.last_alert_time > self.alert_cooldown:
            self.last_alert_time = time.time()
            top = max(detected, key=lambda d: d['confidence'])
            self.trigger_alert(top['class'], top['confidence'], top['bbox'], frame)

        return frame, detected

    def trigger_alert(self, class_name, confidence, bbox, frame):
        """Trigger alert when a wild animal is detected"""

        print(f"\n🚨 ALERT: {class_name} detected!")
        print(f"   Confidence: {confidence:.2f}")
        print(f"   Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

        # Save the frame with detection
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{self.output_dir}/intrusion_{timestamp}_{class_name}.jpg"
        cv2.imwrite(filename, frame)
        print(f"   📸 Image saved: {filename}")

        # Send alert via Telegram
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
                       (10, processed_frame.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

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
