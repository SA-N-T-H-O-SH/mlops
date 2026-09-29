"""
Camera feed engine used by simulator/traffic_controller.py.

Produces frames from a webcam / video file, a folder of dataset images, or a synthetic
fallback, in that order of preference for the requested source.
"""
import glob
import os
import threading
import time

import cv2
import numpy as np

DEFAULT_DATASET_DIR = "data/test/images"


class CameraFeedEngine:
    def __init__(self, source: str = "dataset", dataset_dir: str = DEFAULT_DATASET_DIR):
        self.lock = threading.RLock()
        self.cap = None
        self.mode = "synthetic"
        self.dataset_images = []
        self.dataset_idx = 0
        self.step_counter = 0
        self.reload_source(source, dataset_dir)

    def reload_source(self, source: str, dataset_dir: str = DEFAULT_DATASET_DIR):
        with self.lock:
            self.source = str(source).strip()
            self.dataset_dir = dataset_dir
            self.dataset_images = []
            self.dataset_idx = 0
            self.step_counter = 0
            self.release()

            # 1. Webcam (device index) or video file
            if self.source not in ("synthetic", "dataset"):
                try:
                    src = int(self.source)
                except ValueError:
                    src = self.source
                self.cap = cv2.VideoCapture(src)
                if self.cap.isOpened():
                    self.mode = "webcam" if isinstance(src, int) else "video"
                    print(f"[CAMERA FEED] Opened '{self.source}' ({self.mode})")
                    return
                print(f"[CAMERA FEED] ⚠️ Could not open '{self.source}'. Trying dataset images...")
                self.release()

            # 2. Dataset images
            if self.source != "synthetic":
                for ext in ("*.jpg", "*.jpeg", "*.png"):
                    self.dataset_images.extend(glob.glob(os.path.join(self.dataset_dir, ext)))
                if self.dataset_images:
                    self.dataset_images.sort()
                    self.mode = "dataset"
                    print(f"[CAMERA FEED] Loaded {len(self.dataset_images)} images from '{self.dataset_dir}'")
                    return

            # 3. Synthetic fallback
            self.mode = "synthetic"
            print("[CAMERA FEED] Using synthetic frames.")

    def get_next_frame(self):
        """Returns (frame, filename)"""
        with self.lock:
            frame, name = None, f"frame_{int(time.time() * 1000)}.jpg"
            if self.mode in ("webcam", "video") and self.cap is not None:
                ok, frame = self.cap.read()
                if not ok and self.mode == "video":
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                if ok:
                    name = f"{self.mode}_{int(time.time() * 1000)}.jpg"
                else:
                    frame = None
            elif self.mode == "dataset":
                path = self.dataset_images[self.dataset_idx]
                self.dataset_idx = (self.dataset_idx + 1) % len(self.dataset_images)
                frame, name = cv2.imread(path), os.path.basename(path)

            if frame is None:
                frame = self._synthetic_frame()
                name = f"synthetic_{self.step_counter:04d}.jpg"
            return frame, name

    def _synthetic_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 1] = 75  # green forest tint
        frame[:, :, 0] = 25
        x = int(100 + (self.step_counter * 25) % 440)
        y = int(240 + np.sin(self.step_counter * 0.5) * 60)
        self.step_counter += 1
        cv2.circle(frame, (x, y), 35, (0, 242, 255), -1)
        cv2.putText(frame, "SIMULATED TARGET", (x - 70, y - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 242, 255), 2)
        return frame

    def release(self):
        with self.lock:
            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None
