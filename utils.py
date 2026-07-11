"""
Wildlife Intrusion Detection - Utility Functions
"""

import cv2
import numpy as np
import os
from datetime import datetime

def draw_boundary(frame, boundary_points, label="BOUNDARY"):
    """Draw virtual boundary on frame"""
    cv2.polylines(frame, [boundary_points], False, (0, 0, 255), 2)
    cv2.putText(frame, label, 
               (boundary_points[0][0], boundary_points[0][1] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    return frame

def add_timestamp(frame):
    """Add timestamp overlay to frame"""
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    cv2.putText(frame, timestamp, (10, frame.shape[0] - 10),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return frame

def get_centroid(x1, y1, x2, y2):
    """Calculate centroid of bounding box"""
    return ((x1 + x2) // 2, (y1 + y2) // 2)

def resize_frame(frame, max_width=1280, max_height=720):
    """Resize frame while maintaining aspect ratio"""
    h, w = frame.shape[:2]
    if w > max_width or h > max_height:
        scale = min(max_width / w, max_height / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(frame, (new_w, new_h))
    return frame

def save_detection_frame(frame, class_name, output_dir='outputs'):
    """Save frame with detection"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{output_dir}/detection_{timestamp}_{class_name}.jpg"
    cv2.imwrite(filename, frame)
    return filename