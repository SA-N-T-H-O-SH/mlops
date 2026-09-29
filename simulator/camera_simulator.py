import os
import sys
import glob
import time
import base64
import threading
import requests
import cv2
import numpy as np
from pathlib import Path
from typing import Optional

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

# Ensure root workspace directory is in sys.path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

from Service.config_utils import get_env_with_fallback

# Configurable defaults - Defaulting VIDEO_SOURCE to '0' (Laptop Webcam)
GATEWAY_URL_DEFAULT = get_env_with_fallback("GATEWAY_URL", "http://localhost:8000/ingest")
FRAME_INTERVAL_DEFAULT = get_env_with_fallback("FRAME_INTERVAL", 1.0, float)
VIDEO_SOURCE_DEFAULT = get_env_with_fallback("VIDEO_SOURCE", "0")  # Default to Laptop Webcam '0'
DATASET_DIR_DEFAULT = get_env_with_fallback("DATASET_DIR", "data/test/images")
CAMERA_TOKEN_DEFAULT = get_env_with_fallback("CAMERA_TOKEN", "cam_secret_token_default")
CAMERA_ID = get_env_with_fallback("CAMERA_ID", "sim-cam-01")
PORT_DEFAULT = get_env_with_fallback("PORT", 8003, int)

class CameraEngine:
    """Handles frame acquisition from laptop webcam (device 0), video file, dataset, or synthetic fallback."""
    def __init__(self, source: str = VIDEO_SOURCE_DEFAULT, dataset_dir: str = DATASET_DIR_DEFAULT):
        self.lock = threading.RLock()
        self.source = source
        self.dataset_dir = dataset_dir
        self.cap = None
        self.dataset_images = []
        self.mode = "synthetic"
        self.step_counter = 0
        self.dataset_idx = 0
        self.reload_source(source, dataset_dir)

    def reload_source(self, source: str, dataset_dir: str = DATASET_DIR_DEFAULT):
        with self.lock:
            self.source = str(source).strip()
            self.dataset_dir = dataset_dir
            self.dataset_images = []
            self.step_counter = 0
            self.dataset_idx = 0

            if self.cap is not None:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None

            # 1. Webcam / Video Mode (Default: Laptop Webcam '0')
            if self.source not in ("synthetic", "dataset"):
                try:
                    src = int(self.source)
                except ValueError:
                    src = self.source
                
                self.cap = cv2.VideoCapture(src)
                if self.cap and self.cap.isOpened():
                    self.mode = "webcam" if isinstance(src, int) else "video"
                    print(f"[CAMERA ENGINE] Opened video/webcam source: '{self.source}' (Mode: {self.mode.upper()})")
                    return
                else:
                    print(f"[CAMERA ENGINE] ⚠️ Could not open camera/video source '{self.source}'. Checking dataset...")

            # 2. Dataset Mode Check
            if self.source == "dataset" or os.path.exists(self.dataset_dir):
                valid_exts = ("*.jpg", "*.jpeg", "*.png")
                for ext in valid_exts:
                    self.dataset_images.extend(glob.glob(os.path.join(self.dataset_dir, ext)))
                
                if self.dataset_images:
                    self.dataset_images.sort()
                    self.mode = "dataset"
                    print(f"[CAMERA ENGINE] Loaded {len(self.dataset_images)} dataset images from '{self.dataset_dir}'")
                    return

            # 3. Fallback Synthetic Mode
            self.mode = "synthetic"
            print("[CAMERA ENGINE] Initialized Synthetic Forest Wildlife Generator fallback.")

    def get_frame(self):
        with self.lock:
            img_name = f"frame_{int(time.time()*1000)}.jpg"
            frame = None

            if self.mode in ("webcam", "video") and self.cap is not None:
                ret, frame = self.cap.read()
                if not ret:
                    if self.mode == "video":
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ret, frame = self.cap.read()
                    if not ret:
                        frame = self.generate_synthetic_frame()
                        img_name = f"synthetic_{self.step_counter:04d}.jpg"
                else:
                    img_name = f"laptop_cam_{int(time.time())}.jpg" if self.mode == "webcam" else f"video_{int(time.time())}.jpg"

            elif self.mode == "dataset" and self.dataset_images:
                img_path = self.dataset_images[self.dataset_idx]
                img_name = os.path.basename(img_path)
                frame = cv2.imread(img_path)
                self.dataset_idx = (self.dataset_idx + 1) % len(self.dataset_images)

            else:
                frame = self.generate_synthetic_frame()
                img_name = f"synthetic_{self.step_counter:04d}.jpg"

            if frame is None:
                frame = self.generate_synthetic_frame()

            return frame, img_name

    def generate_synthetic_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:, :, 1] = 75  # Green forest tint
        frame[:, :, 0] = 25
        
        x_center = int(100 + (self.step_counter * 25) % 440)
        y_center = int(240 + np.sin(self.step_counter * 0.5) * 60)
        self.step_counter += 1
        
        cv2.circle(frame, (x_center, y_center), 35, (0, 242, 255), -1)
        cv2.putText(
            frame, 
            "BRUTALIST SIMULATED TARGET", 
            (x_center - 110, y_center - 45), 
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.5, 
            (0, 242, 255), 
            2
        )
        return frame

    def release(self):
        with self.lock:
            if self.cap:
                try:
                    self.cap.release()
                except Exception:
                    pass
                self.cap = None


class SimulatorState:
    """Manages active streaming state, telemetry, and background worker loop."""
    def __init__(self):
        self.lock = threading.RLock()
        self.engine = CameraEngine(source=VIDEO_SOURCE_DEFAULT)
        self.target_url = GATEWAY_URL_DEFAULT
        self.camera_token = CAMERA_TOKEN_DEFAULT
        self.interval = FRAME_INTERVAL_DEFAULT
        
        self.is_streaming = False
        self.thread = None
        self.cancel_requested = False

        # Telemetry
        self.total_sent = 0
        self.success_count = 0
        self.error_count = 0
        self.total_latency_ms = 0.0
        self.last_status = "READY"
        self.last_s3_key = ""
        self.last_filename = ""
        self.logs = []

    def log(self, message: str, level: str = "info"):
        timestamp = time.strftime("%H:%M:%S")
        entry = {"time": timestamp, "msg": message, "level": level}
        with self.lock:
            self.logs.append(entry)
            if len(self.logs) > 60:
                self.logs.pop(0)
        tag = "[SUCCESS]" if level == "success" else ("[ERROR]" if level == "error" else "[INFO]")
        print(f"[SIMULATOR] [{timestamp}] {tag} {message}", flush=True)

    def update_config(self, interval=None, source=None, target_url=None, token=None):
        with self.lock:
            if interval is not None:
                self.interval = max(0.05, float(interval))
            if target_url is not None:
                self.target_url = str(target_url).strip()
            if token is not None:
                self.camera_token = str(token).strip()
            if source is not None and str(source).strip() != self.engine.source:
                self.engine.reload_source(str(source).strip())
        self.log(f"CONFIG UPDATED ➔ Source='{self.engine.source}', Speed={self.interval}s, URL='{self.target_url}'", "info")

    def ingest_single_frame(self):
        with self.lock:
            target_url = self.target_url
            token = self.camera_token

        frame, filename = self.engine.get_frame()
        if frame is None:
            self.log("Frame capture returned None", "error")
            return False, "Capture Failed"

        start_t = time.time()
        try:
            encode_ok, jpeg_bytes = cv2.imencode('.jpg', frame)
            if not encode_ok:
                return False, "Encoding Failed"

            payload = jpeg_bytes.tobytes()
            files = {'file': (filename, payload, 'image/jpeg')}
            headers = {'X-Camera-Token': token} if token else {}
            headers['X-Camera-Id'] = CAMERA_ID

            res = requests.post(target_url, files=files, headers=headers, timeout=(2.0, 4.0))
            latency = (time.time() - start_t) * 1000.0

            with self.lock:
                self.total_sent += 1
                self.total_latency_ms += latency
                self.last_filename = filename

                if res.status_code == 200:
                    self.success_count += 1
                    try:
                        s3_key = res.json().get('s3_key', 'OK')
                    except Exception:
                        s3_key = 'OK'
                    self.last_s3_key = s3_key
                    self.last_status = f"200 OK ({latency:.1f}ms)"
                    self.log(f"INGESTED [{filename}] ➔ {s3_key} ({latency:.1f}ms)", "success")
                    return True, self.last_status
                else:
                    self.error_count += 1
                    self.last_status = f"HTTP {res.status_code}"
                    self.log(f"FAILED [{filename}] ➔ HTTP {res.status_code}: {res.text[:80]}", "error")
                    return False, self.last_status

        except Exception as err:
            latency = (time.time() - start_t) * 1000.0
            with self.lock:
                self.total_sent += 1
                self.error_count += 1
                self.total_latency_ms += latency
                self.last_status = "CONN_ERR"
                self.log(f"CONNECTION ERROR [{filename}] ➔ {err}", "error")
            return False, str(err)

    def start_stream(self):
        with self.lock:
            if self.is_streaming:
                return
            self.is_streaming = True
            self.cancel_requested = False
            self.thread = threading.Thread(target=self._stream_loop, daemon=True)
            self.thread.start()
        self.log("STREAMING STARTED", "success")

    def stop_stream(self):
        with self.lock:
            self.is_streaming = False
            self.cancel_requested = True
        self.log("STREAMING STOPPED", "info")

    def _stream_loop(self):
        while self.is_streaming and not self.cancel_requested:
            start_time = time.time()
            self.ingest_single_frame()
            elapsed = time.time() - start_time
            sleep_needed = max(0.05, self.interval - elapsed)
            
            # Responsive sleep in small chunks
            end_sleep = time.time() + sleep_needed
            while time.time() < end_sleep:
                if not self.is_streaming or self.cancel_requested:
                    break
                time.sleep(0.05)


state = SimulatorState()

# FastAPI Web Application
app = FastAPI(
    title="Laptop Camera Simulator & Brutalist Test Bench",
    description="Raw Neo-Brutalist Live Laptop Camera Testing UI for Wildlife MLOps Pipeline",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ConfigRequest(BaseModel):
    interval: Optional[float] = None
    source: Optional[str] = None
    target_url: Optional[str] = None
    token: Optional[str] = None


@app.get("/video_feed")
def video_feed():
    """Generates MJPEG stream directly from laptop camera for real-time video feed in the Brutalist UI."""
    def generate_mjpeg():
        while True:
            frame, _ = state.engine.get_frame()
            if frame is not None:
                # Add a sharp Neo-Brutalist watermark overlay on the video feed
                h, w = frame.shape[:2]
                cv2.rectangle(frame, (10, 10), (250, 45), (17, 17, 17), -1)
                cv2.rectangle(frame, (10, 10), (250, 45), (0, 234, 255), 2)
                mode_str = f"SRC: {state.engine.source} [{state.engine.mode.upper()}]"
                cv2.putText(frame, mode_str, (20, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 234, 255), 1, cv2.LINE_AA)
                
                encode_ok, jpeg = cv2.imencode('.jpg', frame)
                if encode_ok:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg.tobytes() + b'\r\n')
            time.sleep(0.04) # ~25 FPS live preview

    return StreamingResponse(generate_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.post("/api/start")
def api_start():
    state.start_stream()
    return {"status": "started", "is_streaming": True}

@app.post("/api/stop")
def api_stop():
    state.stop_stream()
    return {"status": "stopped", "is_streaming": False}

@app.post("/api/snapshot")
def api_snapshot():
    ok, msg = state.ingest_single_frame()
    return {"success": ok, "message": msg}

@app.post("/api/config")
def api_config(req: ConfigRequest):
    state.update_config(
        interval=req.interval,
        source=req.source,
        target_url=req.target_url,
        token=req.token
    )
    return {"status": "updated"}

@app.get("/api/status")
def api_status():
    with state.lock:
        avg_lat = (state.total_latency_ms / state.total_sent) if state.total_sent > 0 else 0.0
        return {
            "is_streaming": state.is_streaming,
            "source": state.engine.source,
            "mode": state.engine.mode,
            "interval": state.interval,
            "target_url": state.target_url,
            "token": state.camera_token,
            "total_sent": state.total_sent,
            "success_count": state.success_count,
            "error_count": state.error_count,
            "avg_latency_ms": round(avg_lat, 1),
            "last_status": state.last_status,
            "last_s3_key": state.last_s3_key,
            "last_filename": state.last_filename,
            "logs": list(state.logs)
        }


@app.get("/", response_class=HTMLResponse)
def get_brutalist_ui():
    """Raw, High-Contrast Neo-Brutalist UI for Laptop Camera Testing."""
    html_content = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>⚡ LAPTOP CAM SIMULATOR // BRUTALIST TEST BENCH</title>
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=Space+Mono:ital,wght@0,400;0,700;1,400&family=Syne:wght@700;800&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-color: #F4F4EE;
            --main-black: #111111;
            --accent-yellow: #FFE600;
            --accent-cyan: #00F0FF;
            --accent-red: #FF2E2E;
            --accent-green: #00E66B;
            --accent-purple: #B52EFF;
            --border-thick: 4px solid #111111;
            --shadow-hard: 6px 6px 0px #111111;
            --shadow-sm: 4px 4px 0px #111111;
            --shadow-active: 2px 2px 0px #111111;
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            background-color: var(--bg-color);
            color: var(--main-black);
            font-family: 'Space Mono', monospace;
            padding: 24px;
            line-height: 1.4;
        }

        /* Top Header Banner */
        header {
            background-color: var(--accent-yellow);
            border: var(--border-thick);
            box-shadow: var(--shadow-hard);
            padding: 20px 24px;
            margin-bottom: 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }

        h1 {
            font-family: 'Syne', sans-serif;
            font-size: 2rem;
            font-weight: 800;
            text-transform: uppercase;
            letter-spacing: -1px;
        }

        .badge-tag {
            background-color: var(--main-black);
            color: var(--accent-yellow);
            padding: 6px 14px;
            font-weight: 700;
            font-size: 0.9rem;
            border: 2px solid var(--main-black);
        }

        /* Grid Layout */
        .grid-container {
            display: grid;
            grid-template-columns: 1.2fr 0.8fr;
            gap: 24px;
        }

        @media (max-width: 1024px) {
            .grid-container {
                grid-template-columns: 1fr;
            }
        }

        /* Neo-Brutalist Card Block */
        .card-block {
            background: #FFFFFF;
            border: var(--border-thick);
            box-shadow: var(--shadow-hard);
            padding: 20px;
            margin-bottom: 24px;
            position: relative;
        }

        .card-header {
            background: var(--main-black);
            color: #FFFFFF;
            padding: 10px 14px;
            font-family: 'Syne', sans-serif;
            font-weight: 800;
            text-transform: uppercase;
            font-size: 1.1rem;
            margin: -20px -20px 20px -20px;
            border-bottom: var(--border-thick);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        /* Live Video Box */
        .video-wrapper {
            background: #000000;
            border: var(--border-thick);
            position: relative;
            aspect-ratio: 4/3;
            overflow: hidden;
            display: flex;
            align-items: center;
            justify-content: center;
        }

        .video-wrapper img {
            width: 100%;
            height: 100%;
            object-fit: cover;
        }

        .live-indicator {
            position: absolute;
            top: 12px;
            left: 12px;
            background: var(--accent-red);
            color: #FFF;
            padding: 4px 10px;
            font-weight: 700;
            font-size: 0.8rem;
            border: 2px solid var(--main-black);
            box-shadow: 2px 2px 0px var(--main-black);
            display: flex;
            align-items: center;
            gap: 6px;
        }

        .pulse-dot {
            width: 10px;
            height: 10px;
            background-color: #FFF;
            border-radius: 50%;
            animation: pulse 1s infinite alternate;
        }

        @keyframes pulse {
            0% { opacity: 0.2; }
            100% { opacity: 1.0; }
        }

        /* Stats Counter Grid */
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 12px;
            margin-bottom: 24px;
        }

        @media (max-width: 600px) {
            .stats-grid {
                grid-template-columns: repeat(2, 1fr);
            }
        }

        .stat-box {
            background: #FFFFFF;
            border: var(--border-thick);
            box-shadow: var(--shadow-sm);
            padding: 14px;
            text-align: center;
        }

        .stat-box.cyan { background: var(--accent-cyan); }
        .stat-box.yellow { background: var(--accent-yellow); }
        .stat-box.green { background: var(--accent-green); }
        .stat-box.purple { background: var(--accent-purple); color: #FFF; }

        .stat-value {
            font-family: 'Syne', sans-serif;
            font-size: 1.8rem;
            font-weight: 800;
            line-height: 1;
            margin-top: 6px;
        }

        .stat-label {
            font-size: 0.75rem;
            font-weight: 700;
            text-transform: uppercase;
        }

        /* Controls & Form Inputs */
        .form-group {
            margin-bottom: 16px;
        }

        label {
            display: block;
            font-weight: 700;
            font-size: 0.85rem;
            text-transform: uppercase;
            margin-bottom: 6px;
        }

        input[type="text"], input[type="number"], select {
            width: 100%;
            padding: 12px;
            border: var(--border-thick);
            background: #FFF;
            font-family: 'Space Mono', monospace;
            font-size: 0.95rem;
            font-weight: 700;
            box-shadow: var(--shadow-sm);
            outline: none;
        }

        input[type="text"]:focus, input[type="number"]:focus, select:focus {
            background: #FFFDE6;
            box-shadow: var(--shadow-hard);
        }

        .btn-group {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-top: 20px;
        }

        .btn {
            padding: 14px;
            font-family: 'Syne', sans-serif;
            font-size: 1.05rem;
            font-weight: 800;
            text-transform: uppercase;
            border: var(--border-thick);
            box-shadow: var(--shadow-sm);
            cursor: pointer;
            transition: all 0.08s ease;
            text-align: center;
        }

        .btn:hover {
            transform: translate(-2px, -2px);
            box-shadow: var(--shadow-hard);
        }

        .btn:active {
            transform: translate(2px, 2px);
            box-shadow: var(--shadow-active);
        }

        .btn-start { background: var(--accent-green); color: var(--main-black); }
        .btn-stop { background: var(--accent-red); color: #FFF; }
        .btn-snap { background: var(--accent-cyan); color: var(--main-black); grid-column: span 2; }

        /* Console Log Terminal Box */
        .terminal-box {
            background: #111111;
            color: #00FF66;
            border: var(--border-thick);
            box-shadow: var(--shadow-hard);
            padding: 16px;
            font-size: 0.8rem;
            height: 240px;
            overflow-y: auto;
            font-family: 'Space Mono', monospace;
        }

        .log-entry {
            margin-bottom: 4px;
            word-break: break-all;
        }
        .log-success { color: #00FF66; }
        .log-error { color: #FF3333; }
        .log-info { color: #00F0FF; }

        .slider-container {
            display: flex;
            align-items: center;
            gap: 12px;
        }

        input[type="range"] {
            flex-grow: 1;
            height: 12px;
            background: var(--main-black);
            accent-color: var(--accent-yellow);
            border: 2px solid var(--main-black);
        }
    </style>
</head>
<body>

    <header>
        <div>
            <h1>⚡ LAPTOP CAMERA TEST BENCH</h1>
            <p>BRUTALIST MLOPS FRAME INGESTION SIMULATOR</p>
        </div>
        <div class="badge-tag" id="streamingBadge">STATUS: STANDBY</div>
    </header>

    <!-- Stats Bar -->
    <div class="stats-grid">
        <div class="stat-box yellow">
            <div class="stat-label">Total Ingested</div>
            <div class="stat-value" id="statSent">0</div>
        </div>
        <div class="stat-box green">
            <div class="stat-label">Success 200</div>
            <div class="stat-value" id="statSuccess">0</div>
        </div>
        <div class="stat-box cyan">
            <div class="stat-label">Avg Latency</div>
            <div class="stat-value" id="statLatency">0.0ms</div>
        </div>
        <div class="stat-box purple">
            <div class="stat-label">Active Mode</div>
            <div class="stat-value" id="statMode">WEBCAM</div>
        </div>
    </div>

    <div class="grid-container">
        
        <!-- Left Column: Live Laptop Camera Feed -->
        <div>
            <div class="card-block">
                <div class="card-header">
                    <span>🎥 Live Laptop Video Feed (MJPEG)</span>
                    <span id="resolutionTag">CAM: [DEVICE 0]</span>
                </div>
                <div class="video-wrapper">
                    <div class="live-indicator">
                        <div class="pulse-dot"></div> LIVE FEED
                    </div>
                    <img src="/video_feed" alt="Laptop Camera Stream">
                </div>
            </div>

            <!-- Terminal Output -->
            <div class="card-block">
                <div class="card-header">
                    <span>📟 Ingestion Console Logs</span>
                    <span style="font-size:0.75rem;">LIVE TAIL</span>
                </div>
                <div class="terminal-box" id="terminalLogs">
                    <div class="log-entry log-info">[SIMULATOR] System initialized. Ready to test laptop camera...</div>
                </div>
            </div>
        </div>

        <!-- Right Column: Brutalist Controls & Knobs -->
        <div>
            <div class="card-block">
                <div class="card-header">
                    <span>🎛️ Stream Controls & Knobs</span>
                </div>

                <div class="form-group">
                    <label for="cameraSource">Camera Source Index / Path</label>
                    <input type="text" id="cameraSource" value="0" placeholder="0 for Laptop Webcam, 'synthetic', or video path">
                </div>

                <div class="form-group">
                    <label for="targetUrl">Ingestion Gateway URL</label>
                    <input type="text" id="targetUrl" value="http://localhost:8000/ingest">
                </div>

                <div class="form-group">
                    <label for="cameraToken">Camera Auth Token</label>
                    <input type="text" id="cameraToken" value="cam_secret_token_default">
                </div>

                <div class="form-group">
                    <label>Stream Speed Interval: <span id="intervalVal" style="color:var(--accent-red);">1.0s</span></label>
                    <div class="slider-container">
                        <input type="range" id="intervalSlider" min="0.1" max="5.0" step="0.1" value="1.0">
                    </div>
                </div>

                <button class="btn btn-snap" onclick="applyConfig()">⚙️ APPLY CONFIG UPDATES</button>

                <div class="btn-group">
                    <button class="btn btn-start" onclick="startStream()">▶ START STREAM</button>
                    <button class="btn btn-stop" onclick="stopStream()">⏹ STOP STREAM</button>
                    <button class="btn btn-snap" onclick="snapOnce()">📸 SNAP & INGEST ONE FRAME</button>
                </div>
            </div>

            <!-- Last Response Details -->
            <div class="card-block" style="background:#FFFDE6;">
                <div class="card-header" style="background:var(--accent-purple); color:#FFF;">
                    <span>📌 Last Payload Result</span>
                </div>
                <div style="font-size:0.85rem; font-weight:700;">
                    <p style="margin-bottom:6px;">HTTP STATUS: <span id="lastStatus" style="color:var(--accent-red);">READY</span></p>
                    <p style="margin-bottom:6px;">FILE CAPTURED: <span id="lastFilename" style="color:var(--main-black);">-</span></p>
                    <p>S3 OBJECT KEY: <span id="lastS3Key" style="color:var(--accent-purple); word-break:break-all;">-</span></p>
                </div>
            </div>
        </div>

    </div>

    <script>
        const slider = document.getElementById('intervalSlider');
        const intervalVal = document.getElementById('intervalVal');

        slider.addEventListener('input', (e) => {
            intervalVal.innerText = parseFloat(e.target.value).toFixed(1) + 's';
        });

        async function fetchStatus() {
            try {
                const res = await fetch('/api/status');
                const data = await res.json();

                document.getElementById('statSent').innerText = data.total_sent;
                document.getElementById('statSuccess').innerText = data.success_count;
                document.getElementById('statLatency').innerText = data.avg_latency_ms + 'ms';
                document.getElementById('statMode').innerText = (data.mode || 'WEBCAM').toUpperCase();
                
                document.getElementById('lastStatus').innerText = data.last_status || 'READY';
                document.getElementById('lastFilename').innerText = data.last_filename || '-';
                document.getElementById('lastS3Key').innerText = data.last_s3_key || '-';

                const badge = document.getElementById('streamingBadge');
                if (data.is_streaming) {
                    badge.innerText = 'STATUS: STREAMING LIVE ⚡';
                    badge.style.background = 'var(--accent-red)';
                    badge.style.color = '#FFF';
                } else {
                    badge.innerText = 'STATUS: STANDBY';
                    badge.style.background = 'var(--main-black)';
                    badge.style.color = 'var(--accent-yellow)';
                }

                // Render Logs
                const logBox = document.getElementById('terminalLogs');
                if (data.logs && data.logs.length > 0) {
                    logBox.innerHTML = data.logs.map(l => {
                        let cls = 'log-info';
                        if (l.level === 'success') cls = 'log-success';
                        if (l.level === 'error') cls = 'log-error';
                        return `<div class="log-entry ${cls}">[${l.time}] ${l.msg}</div>`;
                    }).join('');
                    logBox.scrollTop = logBox.scrollHeight;
                }
            } catch (err) {
                console.error("Status fetch error", err);
            }
        }

        async function applyConfig() {
            const src = document.getElementById('cameraSource').value;
            const url = document.getElementById('targetUrl').value;
            const tok = document.getElementById('cameraToken').value;
            const interval = parseFloat(slider.value);

            await fetch('/api/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ source: src, target_url: url, token: tok, interval: interval })
            });
            fetchStatus();
        }

        async function startStream() {
            await applyConfig();
            await fetch('/api/start', { method: 'POST' });
            fetchStatus();
        }

        async function stopStream() {
            await fetch('/api/stop', { method: 'POST' });
            fetchStatus();
        }

        async function snapOnce() {
            await applyConfig();
            await fetch('/api/snapshot', { method: 'POST' });
            fetchStatus();
        }

        // Poll telemetry status every 1 second
        setInterval(fetchStatus, 1000);
        fetchStatus();
    </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)


def ingest_url(url: str) -> str:
    """Accept either the full ingest endpoint or just the gateway / load balancer base URL"""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    return url if url.endswith("/ingest") else f"{url}/ingest"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Camera simulator: streams frames to the ingestion gateway")
    parser.add_argument("--url", help="Gateway ingest URL or base URL, e.g. http://my-alb.amazonaws.com "
                                      "(default: GATEWAY_URL env or http://localhost:8000/ingest)")
    parser.add_argument("--token", help="Camera token (X-Camera-Token) (default: CAMERA_TOKEN env)")
    parser.add_argument("--camera-id", help="Camera id shown on alerts (default: CAMERA_ID env or sim-cam-01)")
    parser.add_argument("--port", type=int, default=PORT_DEFAULT, help="Port for this simulator's web UI (default 8003)")
    args = parser.parse_args()

    if args.url:
        state.target_url = ingest_url(args.url)
    if args.token:
        state.camera_token = args.token
    if args.camera_id:
        CAMERA_ID = args.camera_id

    print(f"🎯 Sending frames to {state.target_url} as camera '{CAMERA_ID}'")
    print(f"🚀 Launching Laptop Camera Simulator & Brutalist Test Bench on http://localhost:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port, log_level="info")
