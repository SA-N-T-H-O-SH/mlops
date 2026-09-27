# 🐾 Wildlife Detection & Active Learning MLOps Platform

An end-to-end production MLOps pipeline designed for real-time camera stream ingestion, YOLO object detection, active learning doubt-range filtering, human-in-the-loop (HITL) bounding box annotation, automated model fine-tuning, MLflow experiment tracking, and operational observability with Prometheus & Grafana.

---

## 🏗️ System Architecture

```
                    ┌───────────────────────────────┐
                    │ 🎛️ Traffic Controller (:8002) │
                    │    or Camera Stream           │
                    └───────────────┬───────────────┘
                                    │ HTTP POST /ingest
                                    ▼
┌───────────────────────────────────────────────────────────────────────┐
│                      🌐 Ingestion Gateway (:8000)                      │
└───────────────┬───────────────────────────────────────┬───────────────┘
                │ Raw Image                             │ Task Metadata
                ▼                                       ▼
    ┌───────────────────────┐               ┌───────────────────────┐
    │ 🪣 MinIO Object Store │               │  🔴 Redis Queue       │
    │        (:9000)        │               │        (:6379)        │
    └───────────┬───────────┘               └───────────┬───────────┘
                │                                       │
                └───────────────────┬───────────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │ 🤖 Inference Worker (YOLO)    │
                    └───────────────┬───────────────┘
                                    │ Log Detections
                                    ▼
                    ┌───────────────────────────────┐
                    │ 🐘 PostgreSQL Database (:5432) │
                    └───────────────┬───────────────┘
                                    │
                                    ├──────────────────────────┐
                                    │ (60% - 75% Confidence)   │ (> 75% Confidence)
                                    ▼                          ▼
                    ┌───────────────────────────────┐  ┌───────────────┐
                    │ 🐾 HITL Web Dashboard (:8001) │  │ Automated     │
                    │   Bounding Box Correction     │  │ Intrusion     │
                    └───────────────┬───────────────┘  │ Alerts        │
                                    │ Ground Truth     └───────────────┘
                                    ▼
                    ┌───────────────────────────────┐
                    │ 🔄 Automated Retraining Loop  │
                    └───────────────┬───────────────┘
                                    │ Loss Curves & Weights
                                    ▼
                    ┌───────────────────────────────┐
                    │ 🧪 MLflow Experiment Tracking │
                    │            (:5000)            │
                    └───────────────────────────────┘
```

---

## 🚀 Microservices & Port Reference Table

| Service / App | Port | URL | Description |
| :--- | :--- | :--- | :--- |
| **Ingestion Gateway** | `8000` | [http://localhost:8000](http://localhost:8000) | REST API for frame ingestion (`/ingest` & `/metrics`) |
| **HITL Web App** | `8001` | [http://localhost:8001](http://localhost:8001) | Bounding box annotation & ground truth verification |
| **Traffic Controller (App 2)** | `8002` | [http://localhost:8002](http://localhost:8002) | Interactive Speed & Batch Control Knobs |
| **Grafana Dashboards** | `3000` | [http://localhost:3000](http://localhost:3000) | Live operational & Data Drift dashboard (`admin` / `admin`) |
| **Prometheus UI** | `9090` | [http://localhost:9090](http://localhost:9090) | Telemetry metrics collector & scrape targets |
| **MLflow Tracking UI** | `5000` | [http://localhost:5000](http://localhost:5000) | Training metrics, loss curves & model registry |
| **MinIO Console** | `9001` | [http://localhost:9001](http://localhost:9001) | S3 Object storage web console (`minioadmin` / `minioadmin`) |
| **PostgreSQL Database** | `5432` | `localhost:5432` | Relational detection events & annotations storage |
| **Redis Queue** | `6379` | `localhost:6379` | Task queue for async worker processing |
| **Redis Exporter** | `9121` | `localhost:9121` | Queue metrics exporter for Prometheus |

---

## Key Features

### 🎯 Active Learning "Range of Doubt" (`0.60` - `0.75`)
Detections with confidence scores between **60% and 75%** are automatically flagged as uncertain and enqueued in the HITL Web Dashboard (`http://localhost:8002`). Annotators draw ground-truth bounding boxes, which feed directly into automated retraining loops.

### 🎛️ Interactive Traffic Controller Knobs (`http://localhost:8002`)
Adjust stream parameters on the fly:
- **Speed Knob**: Real-time slider from `0.05s` (20 FPS) to `5.0s` (0.2 FPS).
- **Batch Size Knob**: Send burst batches from `1` to `50` frames.
- **Source Selection**: Switch between **Dataset Images**, **Synthetic Forest Feed**, or **Webcam**.

### 📊 Observability & Data Drift (Grafana + Prometheus)
- **Operational Metrics**: Ingestion RPS, API latency ($p_{95}/p_{99}$), Redis queue depth.
- **ML Data Drift**: Species detection distribution over time, uncertainty doubt-range trigger rate, and human annotation velocity.

### 📜 Console-Only Fallback Logging
All system configurations log environment variable values (`[CONFIG]`) or default fallback values (`[FALLBACK]`) directly to standard output without external log files.

---

## ⚡ Quick Start Guide

### 1. Start the Docker Stack
```bash
docker-compose up --build
```
> *Note: The simulator is tagged under `profiles: ["simulator"]`, so standard `docker-compose up` runs the core production pipeline cleanly.*

### 2. Launch the Interactive Traffic Controller (App 2)
In a separate terminal:
```bash
python simulator/traffic_controller.py
```
Open **`http://localhost:8002`** to control frame sending speeds and trigger burst batches!

### 3. Send Images via API (cURL Example)
```bash
curl -X POST "http://localhost:8000/ingest" \
     -H "X-Camera-Token: cam_secret_token_default" \
     -F "file=@data/test/images/-123_jpg.rf.0a8c89dd9cbf905f70749c641b251cd8.jpg"
```

### 4. Review & Annotate in HITL Dashboard
Open **`http://localhost:8001`** to verify bounding boxes and save ground-truth annotations for automated retraining.

---

## 🛠️ Simulation Suite Tools (`simulator/`)

- `simulator/traffic_controller.py`: Interactive Web Dashboard with speed & data knobs (Port `8002`).
- `simulator/camera_app.py`: Standalone camera feed generation engine (Dataset, Synthetic, Video/Webcam).
- `simulator/camera_simulator.py`: Headless streaming simulator script.
- `simulator/test_ingest_real.py`: Single API endpoint verification script.

---

## 🧪 Experiment Tracking with MLflow (`http://localhost:5000`)

Automated retraining runs log directly to MLflow:
- **Hyperparameters**: `epochs`, `batch_size`, `lr0`, `optimizer`, `base_model`.
- **Metrics**: `mAP_50`, `mAP_50_95`, `precision`, `recall`, `box_loss`, `cls_loss`.
- **Artifacts**: Fine-tuned PyTorch weights saved to MinIO (`s3://wildlife-images/mlflow`).
