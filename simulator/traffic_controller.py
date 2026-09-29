import os
import sys
import time
import json
import base64
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import requests
import cv2
from pathlib import Path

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
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from simulator.camera_app import CameraFeedEngine
from Service.config_utils import get_env_with_fallback

CAMERA_ID = get_env_with_fallback("CAMERA_ID", "traffic-sim")

app = FastAPI(
    title="Wildlife Ingestion Traffic Controller",
    description="Interactive Web Control Panel with Speed & Data Knobs for Wildlife MLOps Pipeline",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Traffic State & Controller Engine
class TrafficState:
    def __init__(self):
        self.target_url = get_env_with_fallback("GATEWAY_URL", "http://localhost:8000/ingest")
        self.camera_token = get_env_with_fallback("CAMERA_TOKEN", "cam_secret_token_default")
        self.source = get_env_with_fallback("VIDEO_SOURCE", "dataset")
        self.interval = get_env_with_fallback("FRAME_INTERVAL", 1.0, float)  # seconds
        self.batch_size = 5
        self.concurrency = get_env_with_fallback("CONCURRENCY", 1, int)  # parallel senders
        self.sent_times = deque(maxlen=5000)  # completion times, for the measured FPS
        self.is_streaming = False
        self.cancel_requested = False
        
        # Telemetry
        self.total_sent = 0
        self.success_count = 0
        self.error_count = 0
        self.total_latency_ms = 0.0
        self.last_frame_b64 = ""
        self.last_filename = ""
        self.logs = []

        # Feed Engine with Recursive Lock to prevent deadlocks
        self.feed = CameraFeedEngine(source=self.source)
        self.lock = threading.RLock()
        self.thread = None

    def log(self, message: str, level: str = "info"):
        timestamp = time.strftime("%H:%M:%S")
        entry = {"time": timestamp, "msg": message, "level": level}
        with self.lock:
            self.logs.append(entry)
            if len(self.logs) > 50:
                self.logs.pop(0)
        # Always output log entries directly to the console for complete visibility
        lvl_tag = "[SUCCESS]" if level == "success" else ("[ERROR]" if level == "error" else "[INFO]")
        try:
            print(f"[CONTROLLER] [{timestamp}] {lvl_tag} {message}", flush=True)
        except Exception:
            try:
                safe_msg = message.encode('ascii', errors='replace').decode('ascii')
                print(f"[CONTROLLER] [{timestamp}] {lvl_tag} {safe_msg}", flush=True)
            except Exception:
                pass

    def update_config(self, interval=None, batch_size=None, source=None, target_url=None, camera_token=None,
                      concurrency=None):
        with self.lock:
            if interval is not None:
                self.interval = max(0.0, float(interval))
            if batch_size is not None:
                self.batch_size = max(1, min(500, int(batch_size)))
            if concurrency is not None:
                self.concurrency = max(1, min(32, int(concurrency)))
            if target_url is not None:
                self.target_url = str(target_url).strip()
            if camera_token is not None:
                self.camera_token = str(camera_token).strip()
            if source is not None and source != self.source:
                self.source = source
                self.feed.reload_source(source)
        self.log(f"⚙️ Config updated: delay={self.interval}s, parallel senders={self.concurrency}, "
                 f"batch={self.batch_size}, source={self.source}")

    def measured_fps(self, window=5.0):
        """Frames actually completed per second over the last `window` seconds"""
        cutoff = time.time() - window
        with self.lock:
            return round(sum(1 for t in self.sent_times if t >= cutoff) / window, 2)

    def send_one_frame(self):
        if self.cancel_requested:
            return False, "Canceled"

        with self.lock:
            target_url = self.target_url
            token = self.camera_token

        start_time = time.time()
        success = False
        status_msg = ""
        filename = "unknown.jpg"
        b64_str = ""

        try:
            frame, filename = self.feed.get_next_frame()

            if frame is None:
                msg = f"⚠️ Frame captured is None for '{filename}'"
                self.log(msg, "error")
                return False, "Frame captured is None"

            encode_success, jpeg_bytes = cv2.imencode('.jpg', frame)
            if not encode_success or jpeg_bytes is None:
                msg = f"⚠️ OpenCV image encoding failed for '{filename}'"
                self.log(msg, "error")
                return False, "Image encoding failed"

            payload = jpeg_bytes.tobytes()
            b64_str = base64.b64encode(payload).decode('utf-8')

            files = {'file': (filename, payload, 'image/jpeg')}
            headers = {'X-Camera-Token': token} if token else {}
            headers['X-Camera-Id'] = CAMERA_ID
            
            # Fast connect & read timeouts so slow/failing endpoints don't block the stream loop
            res = requests.post(target_url, files=files, headers=headers, timeout=(1.5, 2.5))
            latency = (time.time() - start_time) * 1000.0

            with self.lock:
                self.total_sent += 1
                self.sent_times.append(time.time())
                self.total_latency_ms += latency
                self.last_frame_b64 = b64_str
                self.last_filename = filename

                if res.status_code == 200:
                    self.success_count += 1
                    success = True
                    try:
                        res_json = res.json()
                        s3_key = res_json.get('s3_key', '')
                    except Exception:
                        s3_key = ''
                    status_msg = f"200 OK ({latency:.1f}ms) - {s3_key}"
                    msg = f"✅ Ingested '{filename}' ➔ {status_msg}"
                    self.log(msg, "success")
                else:
                    self.error_count += 1
                    status_msg = f"HTTP {res.status_code}: {res.text[:120]}"
                    msg = f"❌ Failed '{filename}' ➔ {status_msg}"
                    self.log(msg, "error")

        except requests.exceptions.RequestException as req_err:
            latency = (time.time() - start_time) * 1000.0
            with self.lock:
                self.total_sent += 1
                self.error_count += 1
                self.total_latency_ms += latency
                if b64_str:
                    self.last_frame_b64 = b64_str
                self.last_filename = filename
                msg = f"❌ Connection Error sending '{filename}' to {target_url}: {req_err}"
                self.log(msg, "error")
            status_msg = str(req_err)

        except Exception as err:
            latency = (time.time() - start_time) * 1000.0
            with self.lock:
                self.total_sent += 1
                self.error_count += 1
                self.total_latency_ms += latency
                if b64_str:
                    self.last_frame_b64 = b64_str
                self.last_filename = filename
                msg = f"❌ Unexpected Error sending '{filename}': {err}"
                self.log(msg, "error")
            status_msg = str(err)

        return success, status_msg

state = TrafficState()

def responsive_sleep(seconds: float, check_streaming: bool = True):
    """Sleeps in small 20ms chunks so pause/cancel requests take effect immediately."""
    end_time = time.time() + seconds
    while time.time() < end_time:
        if state.cancel_requested:
            break
        if check_streaming and not state.is_streaming:
            break
        time.sleep(0.02)

def _sender_loop(slot):
    """One of `concurrency` parallel senders; exits when streaming stops or the knob is lowered"""
    while state.is_streaming and not state.cancel_requested and slot < state.concurrency:
        start = time.time()
        try:
            state.send_one_frame()
        except Exception as frame_err:
            state.log(f"⚠️ Error in background streaming frame: {frame_err}", "error")
        sleep_time = max(0.0, state.interval - (time.time() - start))
        if sleep_time:
            responsive_sleep(sleep_time, check_streaming=True)


def background_streaming_loop():
    print("[STREAM] 🚀 Background traffic streaming loop started.", flush=True)
    state.log(f"🚀 Streaming with {state.concurrency} parallel sender(s)", "info")
    senders = {}
    try:
        # Keep one thread per slot; the "parallel senders" knob can change while streaming
        while state.is_streaming and not state.cancel_requested:
            for slot in range(state.concurrency):
                if slot not in senders or not senders[slot].is_alive():
                    senders[slot] = threading.Thread(target=_sender_loop, args=(slot,), daemon=True)
                    senders[slot].start()
            time.sleep(0.2)
        for t in senders.values():
            t.join(timeout=5)
    except Exception as err:
        state.log(f"❌ Background streaming loop exception: {err}", "error")
    finally:
        state.is_streaming = False
        print("[STREAM] 🛑 Background traffic streaming loop stopped.", flush=True)
        state.log("🛑 Background traffic streaming loop stopped", "info")

# API Request Models
class ConfigUpdateModel(BaseModel):
    interval: float = None
    batch_size: int = None
    source: str = None
    target_url: str = None
    camera_token: str = None
    concurrency: int = None

@app.get("/api/stats")
def get_stats():
    with state.lock:
        avg_lat = (state.total_latency_ms / state.total_sent) if state.total_sent > 0 else 0.0
        # Target rate: each sender sends one frame per `interval` (0 = as fast as the gateway answers)
        target_fps = round(state.concurrency / state.interval, 2) if state.interval > 0 else None
    measured = state.measured_fps()
    with state.lock:
        return {
            "target_url": state.target_url,
            "camera_token": state.camera_token,
            "source": state.source,
            "interval": state.interval,
            "fps": target_fps,
            "measured_fps": measured,
            "concurrency": state.concurrency,
            "batch_size": state.batch_size,
            "is_streaming": state.is_streaming,
            "total_sent": state.total_sent,
            "success_count": state.success_count,
            "error_count": state.error_count,
            "avg_latency_ms": round(avg_lat, 1),
            "last_filename": state.last_filename,
            "last_frame_b64": state.last_frame_b64,
            "logs": list(state.logs)
        }

@app.post("/api/config")
def update_config(body: ConfigUpdateModel):
    state.update_config(
        interval=body.interval,
        batch_size=body.batch_size,
        source=body.source,
        target_url=body.target_url,
        camera_token=body.camera_token,
        concurrency=body.concurrency
    )
    return {"status": "success", "message": "Configuration updated"}

@app.post("/api/stream/start")
def start_stream():
    state.cancel_requested = False
    with state.lock:
        already_running = state.is_streaming and state.thread is not None and state.thread.is_alive()
        if not already_running:
            state.is_streaming = True
            state.thread = threading.Thread(target=background_streaming_loop, daemon=True)
            state.thread.start()
            state.log("▶️ Live stream started", "info")
    return {"status": "streaming", "is_streaming": True}

@app.post("/api/stream/stop")
def stop_stream():
    with state.lock:
        state.is_streaming = False
        state.cancel_requested = True
        state.log("⏸️ Stream & Burst Stopped Immediately", "info")
    return {"status": "paused", "is_streaming": False}

@app.post("/api/send/single")
def send_single():
    success, msg = state.send_one_frame()
    return {"status": "success" if success else "error", "message": msg}

@app.post("/api/send/batch")
def send_batch(background_tasks: BackgroundTasks):
    batch_count = state.batch_size
    state.cancel_requested = False
    state.log(f"💥 Batch Burst triggered: sending {batch_count} frames...", "info")
    
    def send_batch_frame(_):
        if state.cancel_requested:
            return
        try:
            state.send_one_frame()
        except Exception as err:
            state.log(f"⚠️ Error in batch frame: {err}", "error")
        if state.interval:
            responsive_sleep(state.interval, check_streaming=False)

    def run_batch():
        started = time.time()
        with ThreadPoolExecutor(max_workers=state.concurrency) as pool:
            list(pool.map(send_batch_frame, range(batch_count)))
        took = time.time() - started
        if state.cancel_requested:
            state.log("🛑 Batch burst canceled by user request.", "info")
        state.log(f"✅ Completed batch burst of {batch_count} frames in {took:.1f}s "
                  f"({batch_count / max(took, 0.001):.1f} fps, {state.concurrency} parallel)", "success")

    background_tasks.add_task(run_batch)
    return {"status": "batch_started", "batch_size": batch_count}

@app.get("/", response_class=HTMLResponse)
def index_page():
    return """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>🎛️ TRAFFIC SIMULATION CONTROLLER</title>
    <link href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Space+Mono:wght@400;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-canvas: #F5F5F0;
            --bg-card: #FFFFFF;
            --border-black: #000000;
            --text-black: #111111;
            --accent-yellow: #FFE600;
            --accent-cyan: #00E5FF;
            --accent-red: #FF3344;
            --accent-green: #00E676;
            --accent-lime: #C6FF00;
            --accent-pink: #FF2E93;
            --accent-emerald: #00B368;
            --accent-rose: #F0243E;
            --text-muted: #6B6B6B;
            --border-color: #000000;
            --shadow-sm: 3px 3px 0px #000000;
            --shadow-md: 5px 5px 0px #000000;
            --shadow-heavy: 6px 6px 0px #000000;
        }

        * { box-sizing: border-box; margin: 0; padding: 0; border-radius: 0 !important; }
        
        body {
            font-family: 'Space Mono', monospace;
            background-color: var(--bg-canvas);
            color: var(--text-black);
            padding: 1.5rem 2rem;
            min-height: 100vh;
            -webkit-font-smoothing: antialiased;
        }

        header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 1.5rem;
            padding: 1.2rem 1.6rem;
            background: #FFFFFF;
            color: #000000;
            border: 3.5px solid #000000;
            box-shadow: var(--shadow-md);
        }

        h1 {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.45rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: -0.5px;
            color: #000000;
        }

        .badge-live {
            background-color: var(--accent-green);
            color: #000000;
            padding: 0.4rem 0.85rem;
            font-size: 0.82rem;
            font-weight: 700;
            text-transform: uppercase;
            border: 2.5px solid #000000;
            box-shadow: var(--shadow-sm);
        }

        .grid-layout {
            display: grid;
            grid-template-columns: 330px 1fr 370px;
            gap: 1.5rem;
        }

        .card {
            background: var(--bg-card);
            border: 3px solid #000000;
            padding: 1.25rem;
            display: flex;
            flex-direction: column;
            gap: 1.1rem;
            box-shadow: var(--shadow-md);
        }

        .card-title {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 0.95rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            color: #000000;
            background: var(--accent-yellow);
            border: 2.5px solid #000000;
            padding: 0.55rem 0.75rem;
            box-shadow: var(--shadow-sm);
            display: flex;
            align-items: center;
            justify-content: space-between;
        }

        .knob-group {
            display: flex;
            flex-direction: column;
            gap: 0.45rem;
        }

        .knob-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            color: #000000;
            letter-spacing: 0.5px;
            display: flex;
            justify-content: space-between;
        }

        .knob-val {
            font-weight: 700;
            color: #000000;
            background: var(--accent-cyan);
            padding: 0.1rem 0.4rem;
            border: 1.5px solid #000000;
        }

        input[type="range"] {
            width: 100%;
            height: 12px;
            background: #FFFFFF;
            border: 2.5px solid #000000;
            outline: none;
            accent-color: #000000;
            cursor: pointer;
            box-shadow: 2px 2px 0px #000000;
        }

        select, input[type="text"] {
            width: 100%;
            padding: 0.6rem 0.75rem;
            background: #FFFFFF;
            border: 2.5px solid #000000;
            color: #000000;
            font-size: 0.85rem;
            font-weight: 700;
            font-family: 'JetBrains Mono', monospace;
            box-shadow: 3px 3px 0px #000000;
        }

        .btn-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem;
            margin-top: 0.5rem;
        }

        button {
            padding: 0.7rem 1.1rem;
            font-weight: 800;
            font-size: 0.85rem;
            font-family: 'JetBrains Mono', monospace;
            text-transform: uppercase;
            cursor: pointer;
            border: 3px solid #000000;
            box-shadow: 4px 4px 0px #000000;
            transition: all 0.1s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            gap: 0.5rem;
        }

        button:hover {
            transform: translate(-2px, -2px);
            box-shadow: 6px 6px 0px #000000;
        }

        button:active {
            transform: translate(2px, 2px);
            box-shadow: 2px 2px 0px #000000;
        }

        .btn-start { background: var(--accent-lime); color: #000000; }
        .btn-pause { background: var(--accent-yellow); color: #000000; }
        .btn-burst { background: var(--accent-cyan); color: #000000; }
        .btn-step { background: var(--accent-pink); color: #FFFFFF; }

        .canvas-preview {
            width: 100%;
            height: 360px;
            background: #000000;
            border: 4px solid #000000;
            box-shadow: var(--shadow-heavy);
            display: flex;
            align-items: center;
            justify-content: center;
            overflow: hidden;
            position: relative;
        }

        .canvas-preview img {
            max-width: 100%;
            max-height: 100%;
            object-fit: contain;
        }

        .stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 0.75rem;
        }

        .stat-box {
            background: #FFFFFF;
            border: 3px solid #000000;
            padding: 0.75rem;
            box-shadow: 3px 3px 0px #000000;
            text-align: center;
        }

        .stat-num {
            font-size: 1.4rem;
            font-weight: 800;
            font-family: 'JetBrains Mono', monospace;
            color: #000000;
        }

        .stat-lbl {
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            color: #000000;
            margin-top: 0.2rem;
        }

        .log-box {
            background: #000000;
            color: var(--accent-lime);
            border: 3.5px solid #000000;
            box-shadow: var(--shadow-heavy);
            height: 220px;
            padding: 0.75rem;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 0.3rem;
        }

        .log-line { color: var(--text-muted); }
        .log-success { color: var(--accent-emerald); }
        .log-error { color: var(--accent-rose); }

        @media (max-width: 1024px) {
            .grid-layout { grid-template-columns: 1fr; }
        }
    </style>
</head>
<body>

    <header>
        <div>
            <h1>🎛️ Ingestion Traffic Controller (App 2)</h1>
            <p style="color: var(--text-muted); font-size: 0.85rem; margin-top: 0.2rem;">
                Interactive Speed & Batch Control Knobs for Wildlife MLOps Pipeline
            </p>
        </div>
        <div id="streamBadge" class="badge-live" style="background: #1e293b; color: var(--text-muted); border-color: var(--border-color);">
            ⏸️ Stream Paused
        </div>
    </header>

    <div class="grid-layout">
        <!-- Left Panel: Interactive Knobs & Sliders -->
        <div class="card">
            <div class="card-title">🎚️ Transmission Knobs</div>

            <!-- Speed Knob -->
            <div class="knob-group">
                <div class="knob-label">
                    <span>Delay per Sender</span>
                    <span class="knob-val" id="speedVal">1.0s</span>
                </div>
                <input type="range" id="speedKnob" min="0" max="5.0" step="0.05" value="1.0" oninput="updateKnobs()">
                <div style="display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--text-muted);">
                    <span>⚡ 0s = no delay (max speed)</span>
                    <span>5s 🐢</span>
                </div>
            </div>

            <!-- Parallel Senders Knob -->
            <div class="knob-group">
                <div class="knob-label">
                    <span>Parallel Senders</span>
                    <span class="knob-val" id="concVal">1</span>
                </div>
                <input type="range" id="concKnob" min="1" max="32" step="1" value="1" oninput="updateKnobs()">
                <div style="display: flex; justify-content: space-between; font-size: 0.7rem; color: var(--text-muted);">
                    <span>1 = one frame at a time</span>
                    <span>32 in flight 🚀</span>
                </div>
            </div>

            <!-- Batch Size Knob -->
            <div class="knob-group">
                <div class="knob-label">
                    <span>Batch Burst Size</span>
                    <span class="knob-val" id="batchVal">5 frames</span>
                </div>
                <input type="range" id="batchKnob" min="1" max="500" step="1" value="5" oninput="updateKnobs()">
            </div>

            <!-- Data Source Selector Knob -->
            <div class="knob-group">
                <div class="knob-label">
                    <span>Data Source</span>
                </div>
                <select id="sourceSelect" onchange="updateKnobs()">
                    <option value="dataset" selected>📁 Dataset Images (data/test/images)</option>
                    <option value="synthetic">🌲 Synthetic Forest Wildlife Feed</option>
                    <option value="0">📷 Live Webcam Feed (Index 0)</option>
                </select>
            </div>

            <!-- Gateway URL & Token -->
            <div class="knob-group">
                <div class="knob-label">Target Ingestion URL</div>
                <input type="text" id="targetUrlInput" value="http://localhost:8000/ingest" onchange="updateKnobs()">
            </div>

            <div class="knob-group">
                <div class="knob-label">Camera Auth Token</div>
                <input type="text" id="tokenInput" value="cam_secret_token_default" onchange="updateKnobs()">
            </div>

            <!-- Control Buttons -->
            <div class="btn-grid">
                <button class="btn-start" id="startBtn" onclick="toggleStream(true)">▶️ Start Stream</button>
                <button class="btn-pause" id="pauseBtn" onclick="toggleStream(false)">⏸️ Pause</button>
                <button class="btn-burst" onclick="triggerBurst()">💥 Batch Burst</button>
                <button class="btn-step" onclick="sendSingle()">📸 Step Frame</button>
            </div>
        </div>

        <!-- Middle Panel: Live Camera Feed Preview -->
        <div class="card">
            <div class="card-title">
                <span>📹 Frame Transmission Preview</span>
                <span id="frameName" style="font-size: 0.8rem; color: var(--text-muted);">No frame transmitted</span>
            </div>
            <div class="canvas-preview">
                <img id="previewImg" src="" alt="Frame preview will appear here" style="display: none;">
                <div id="previewPlaceholder" style="color: var(--text-muted); font-size: 0.9rem;">
                    Click Start Stream or Step Frame to simulate ingestion
                </div>
            </div>

            <div class="stats-grid">
                <div class="stat-box">
                    <div class="stat-num" id="statFps">1.0</div>
                    <div class="stat-lbl">Target Rate (FPS)</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num" id="statMeasuredFps">0</div>
                    <div class="stat-lbl">Measured Rate (FPS, last 5s)</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num" id="statAvgLat">0 ms</div>
                    <div class="stat-lbl">Avg Ingestion Latency</div>
                </div>
            </div>
        </div>

        <!-- Right Panel: Real-time Telemetry & Live Logs -->
        <div class="card">
            <div class="card-title">📊 Live Telemetry</div>

            <div class="stats-grid">
                <div class="stat-box">
                    <div class="stat-num" id="statTotal">0</div>
                    <div class="stat-lbl">Total Frames Sent</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num" id="statSuccess" style="color: var(--accent-emerald);">0</div>
                    <div class="stat-lbl">Success (200 OK)</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num" id="statErrors" style="color: var(--accent-rose);">0</div>
                    <div class="stat-lbl">Errors</div>
                </div>
                <div class="stat-box">
                    <div class="stat-num" id="statRate">100%</div>
                    <div class="stat-lbl">Success Rate</div>
                </div>
            </div>

            <div class="card-title" style="margin-top: 0.5rem;">📜 Live Ingestion Logs</div>
            <div class="log-box" id="logBox">
                <div class="log-line">[SYSTEM] Controller ready on Port 8002.</div>
            </div>
        </div>
    </div>

    <script>
        let isStreaming = false;

        function updateKnobs() {
            const interval = parseFloat(document.getElementById('speedKnob').value);
            const batch_size = parseInt(document.getElementById('batchKnob').value);
            const concurrency = parseInt(document.getElementById('concKnob').value);
            const source = document.getElementById('sourceSelect').value;
            const target_url = document.getElementById('targetUrlInput').value;
            const camera_token = document.getElementById('tokenInput').value;

            document.getElementById('speedVal').innerText = interval + 's';
            document.getElementById('batchVal').innerText = batch_size + ' frames';
            document.getElementById('concVal').innerText = concurrency;

            fetch('/api/config', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ interval, batch_size, source, target_url, camera_token, concurrency })
            });
        }

        async function toggleStream(start) {
            const badge = document.getElementById('streamBadge');
            if (!start) {
                badge.className = 'badge-live';
                badge.innerHTML = '⏸️ Stream Paused';
                badge.style.background = '#1e293b';
                badge.style.color = '#94a3b8';
            } else {
                badge.className = 'badge-live';
                badge.innerHTML = '🟢 Streaming Active';
                badge.style.background = '#064e3b';
                badge.style.color = '#10b981';
            }
            const endpoint = start ? '/api/stream/start' : '/api/stream/stop';
            try {
                await fetch(endpoint, { method: 'POST' });
            } catch (err) {
                console.error('Toggle stream error:', err);
            }
            fetchStats();
        }

        async function sendSingle() {
            await fetch('/api/send/single', { method: 'POST' });
            fetchStats();
        }

        async function triggerBurst() {
            await fetch('/api/send/batch', { method: 'POST' });
            fetchStats();
        }

        async function fetchStats() {
            try {
                const res = await fetch('/api/stats');
                const data = await res.json();

                // Update stream status badge
                const badge = document.getElementById('streamBadge');
                if (data.is_streaming) {
                    badge.className = 'badge-live';
                    badge.innerHTML = '🟢 Streaming Active';
                    badge.style.background = '#064e3b';
                    badge.style.color = '#10b981';
                } else {
                    badge.className = 'badge-live';
                    badge.innerHTML = '⏸️ Stream Paused';
                    badge.style.background = '#1e293b';
                    badge.style.color = '#94a3b8';
                }

                // Update knobs inputs if not focused
                if (document.activeElement !== document.getElementById('speedKnob')) {
                    document.getElementById('speedKnob').value = data.interval;
                    document.getElementById('speedVal').innerText = data.interval + 's';
                }
                if (document.activeElement !== document.getElementById('concKnob')) {
                    document.getElementById('concKnob').value = data.concurrency;
                    document.getElementById('concVal').innerText = data.concurrency;
                }
                if (document.activeElement !== document.getElementById('batchKnob')) {
                    document.getElementById('batchKnob').value = data.batch_size;
                    document.getElementById('batchVal').innerText = data.batch_size + ' frames';
                }

                // Update stats numbers
                document.getElementById('statTotal').innerText = data.total_sent;
                document.getElementById('statSuccess').innerText = data.success_count;
                document.getElementById('statErrors').innerText = data.error_count;
                document.getElementById('statAvgLat').innerText = data.avg_latency_ms + ' ms';
                document.getElementById('statFps').innerText = data.fps === null ? 'MAX' : data.fps;
                document.getElementById('statMeasuredFps').innerText = data.measured_fps;

                const successRate = data.total_sent > 0 
                    ? ((data.success_count / data.total_sent) * 100).toFixed(1) + '%' 
                    : '100%';
                document.getElementById('statRate').innerText = successRate;

                // Update frame preview
                if (data.last_frame_b64) {
                    const img = document.getElementById('previewImg');
                    img.src = 'data:image/jpeg;base64,' + data.last_frame_b64;
                    img.style.display = 'block';
                    document.getElementById('previewPlaceholder').style.display = 'none';
                    document.getElementById('frameName').innerText = data.last_filename;
                }

                // Update log box
                const logBox = document.getElementById('logBox');
                logBox.innerHTML = '';
                data.logs.forEach(log => {
                    const line = document.createElement('div');
                    line.className = `log-line ${log.level === 'success' ? 'log-success' : log.level === 'error' ? 'log-error' : ''}`;
                    line.innerText = `[${log.time}] ${log.msg}`;
                    logBox.appendChild(line);
                });
                logBox.scrollTop = logBox.scrollHeight;

            } catch (err) {
                console.error('Telemetry fetch error:', err);
            }
        }

        // Non-overlapping poll: wait 800ms AFTER fetch completes before scheduling next request
        async function pollStatsLoop() {
            await fetchStats();
            setTimeout(pollStatsLoop, 800);
        }
        pollStatsLoop();
    </script>
</body>
</html>
"""

def ingest_url(url: str) -> str:
    """Accept either the full ingest endpoint or just the gateway / load balancer base URL"""
    url = url.strip().rstrip("/")
    if "://" not in url:
        url = f"http://{url}"
    return url if url.endswith("/ingest") else f"{url}/ingest"


if __name__ == "__main__":
    import argparse
    import uvicorn

    parser = argparse.ArgumentParser(description="Traffic controller: load generator for the ingestion gateway")
    parser.add_argument("--url", help="Gateway ingest URL or base URL, e.g. http://my-alb.amazonaws.com "
                                      "(default: GATEWAY_URL env or http://localhost:8000/ingest)")
    parser.add_argument("--token", help="Camera token (X-Camera-Token) (default: CAMERA_TOKEN env)")
    parser.add_argument("--camera-id", help="Camera id shown on alerts (default: CAMERA_ID env or traffic-sim)")
    parser.add_argument("--port", type=int, default=8002, help="Port for this controller's web UI (default 8002)")
    parser.add_argument("--concurrency", type=int, help="Parallel senders, 1-32 (default 1; also a knob in the UI)")
    parser.add_argument("--interval", type=float, help="Delay per sender in seconds, 0 = no delay (default 1.0)")
    args = parser.parse_args()

    if args.url:
        state.target_url = ingest_url(args.url)
    if args.token:
        state.camera_token = args.token
    if args.camera_id:
        CAMERA_ID = args.camera_id
    if args.concurrency or args.interval is not None:
        state.update_config(interval=args.interval, concurrency=args.concurrency)

    print(f"🎯 Sending frames to {state.target_url} as camera '{CAMERA_ID}' "
          f"({state.concurrency} parallel sender(s), {state.interval}s delay)")
    print(f"🚀 Starting App 2: Interactive Traffic Controller Web App on http://localhost:{args.port}")
    uvicorn.run(app, host="0.0.0.0", port=args.port)
