import os
import time
import requests
import cv2
import numpy as np

# Configurable settings
GATEWAY_URL = os.getenv("GATEWAY_URL", "http://localhost:8000/ingest")
FRAME_INTERVAL = float(os.getenv("FRAME_INTERVAL", "2.0")) # seconds between frames
VIDEO_SOURCE = os.getenv("VIDEO_SOURCE", "0") # Webcam index '0' or path to video file or 'synthetic'
CAMERA_TOKEN = os.getenv("CAMERA_TOKEN", "cam_secret_token_default")
HEADLESS = os.getenv("HEADLESS", "False").lower() == "true"

class CameraSimulator:
    def __init__(self, source=VIDEO_SOURCE, target_url=GATEWAY_URL, interval=FRAME_INTERVAL, token=CAMERA_TOKEN, headless=HEADLESS):
        self.source = source
        self.target_url = target_url
        self.interval = interval
        self.token = token
        self.headless = headless
        self.cap = None
        
        # Determine if we should run in synthetic mode
        self.is_synthetic = False
        if source == "synthetic":
            self.is_synthetic = True
        else:
            # Try to open the source
            try:
                # If numeric string, convert to integer (webcam index)
                src = int(source)
            except ValueError:
                src = source
                
            self.cap = cv2.VideoCapture(src)
            if not self.cap.isOpened():
                print(f"⚠️ Could not open video source '{source}'. Switching to synthetic frame generation.")
                self.is_synthetic = True
                
        print(f"📸 Camera Simulator initialized.")
        print(f"🔗 Target Ingestion URL: {self.target_url}")
        print(f"⏱️ Interval: {self.interval} seconds")
        print(f"🔑 Camera Token: {self.token[:4]}****" if self.token else "🔑 Camera Token: None")
        print(f"🖥️ GUI Mode: {'Disabled (Headless)' if self.headless else 'Enabled'}")
        print(f"🎬 Mode: {'Synthetic Shapes' if self.is_synthetic else 'Video/Webcam Stream'}")

    def generate_synthetic_frame(self, step):
        """Generates a synthetic frame with a moving circle representing an animal"""
        # Create dark green canvas (forest background)
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 1] = 80  # green background
        frame[:, :, 0] = 30
        
        # Calculate moving coordinates for the "animal" circle
        # It crosses the boundary (around x = 320) over time
        x_center = int(100 + (step * 25) % 440)
        y_center = int(240 + np.sin(step * 0.5) * 60)
        
        # Draw the virtual boundary line (represented as coordinates 200, 200 to 440, 280)
        # This matches the default env parameters Boundary_X1, Boundary_Y1, etc.
        cv2.line(frame, (200, 200), (440, 280), (0, 0, 255), 2)
        cv2.putText(frame, "Boundary Line (Fence)", (200, 190), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        
        # Draw the "animal" shape (yellow circle)
        cv2.circle(frame, (x_center, y_center), 30, (0, 242, 255), -1)
        cv2.putText(frame, "Mock Target", (x_center - 40, y_center - 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 242, 255), 2)
        
        return frame

    def run(self):
        print("🚀 Starting camera simulation stream...")
        step = 0
        
        try:
            while True:
                start_time = time.time()
                
                # Capture or generate frame
                if self.is_synthetic:
                    frame = self.generate_synthetic_frame(step)
                    step += 1
                else:
                    ret, frame = self.cap.read()
                    if not ret:
                        print("🎬 Video file completed or camera disconnected. Restarting stream...")
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Rewind video
                        continue
                
                # Compress frame to JPEG bytes
                _, jpeg_bytes = cv2.imencode('.jpg', frame)
                payload = jpeg_bytes.tobytes()
                
                # Send HTTP POST to FastAPI
                try:
                    files = {'file': ('frame.jpg', payload, 'image/jpeg')}
                    headers = {'X-Camera-Token': self.token} if self.token else {}
                    response = requests.post(self.target_url, files=files, headers=headers, timeout=5)
                    
                    if response.status_code == 200:
                        res_json = response.json()
                        print(f"✅ Ingested frame: {res_json.get('s3_key')}")
                    else:
                        print(f"❌ Failed to ingest. Gateway returned status: {response.status_code}")
                except requests.exceptions.RequestException as req_err:
                    print(f"❌ Connection error sending frame (retrying next interval): {req_err}")
                
                # Show local visualization if window support exists and not headless
                if not self.headless:
                    try:
                        cv2.imshow("Camera Simulator (Stream Output)", frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            print("Quit requested by user.")
                            break
                    except cv2.error:
                        # Headless environment fallback
                        self.headless = True
                        print("⚠️ cv2.imshow failed. Falling back to headless mode.")
                
                # Calculate sleep to maintain constant FPS
                elapsed = time.time() - start_time
                sleep_duration = max(0.1, self.interval - elapsed)
                time.sleep(sleep_duration)
                
        except KeyboardInterrupt:
            print("\n🛑 Simulator stream stopped manually.")
        finally:
            if self.cap:
                self.cap.release()
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
            print("👋 Closed simulator.")

if __name__ == "__main__":
    # If no video device is attached or it fails, we fall back to generating synthetic moving targets.
    sim = CameraSimulator(source=VIDEO_SOURCE)
    sim.run()
