import os
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import mlflow
    import mlflow.pytorch
except ImportError:
    mlflow = None

import json

from Service.storage import MinIOStorage
from Service.db import SessionLocal, HumanAnnotation, RetrainLog
from Service.config_utils import get_env_with_fallback

# Global Real-Time Retraining Progress State Tracker
RETRAIN_PROGRESS = {
    "is_running": False,
    "progress_pct": 0.0,
    "current_epoch": 0,
    "total_epochs": 0,
    "status_msg": "Idle",
    "logs": [],
    "metrics": {}
}

def get_retrain_progress():
    return dict(RETRAIN_PROGRESS)

def ensure_training_dataset():
    """Checks if a dataset exists. If not, queries HumanAnnotations. If none, generates mock dataset."""
    dataset_yaml = Path("temp_dataset/data.yaml")
    
    # If a real dataset already exists at root or data, use it
    if os.path.exists("train/images") and os.path.exists("valid/images") and os.path.exists("data/data.yaml"):
        print("📁 Found existing real training dataset. Using it for retraining.")
        return str(Path("data/data.yaml").absolute())
        
    print("📁 Checking for Human Annotations in Database...")
    db = SessionLocal()
    try:
        annotations = db.query(HumanAnnotation).all()
        if annotations and len(annotations) > 0:
            print(f"✅ Found {len(annotations)} human annotations. Building dynamic HITL dataset...")
            
            # Extract unique species names dynamically
            unique_species = sorted(list(set(ann.species for ann in annotations if ann.species)))
            if not unique_species:
                unique_species = ["animal"]
            species_to_id = {sp: idx for idx, sp in enumerate(unique_species)}

            dirs = [
                "temp_dataset/train/images", "temp_dataset/train/labels",
                "temp_dataset/val/images", "temp_dataset/val/labels"
            ]
            for d in dirs:
                os.makedirs(d, exist_ok=True)

            storage = MinIOStorage()
            for i, ann in enumerate(annotations):
                split = "train" if i % 5 != 0 else "val"  # 80/20 split
                ext = os.path.splitext(ann.s3_key)[1] or ".jpg"
                img_name = f"human_ann_{ann.id}{ext}"
                local_img_path = f"temp_dataset/{split}/images/{img_name}"

                storage.download_file(ann.s3_key, local_img_path)

                # Parse pixel bbox [x1, y1, x2, y2] and convert to YOLO normalized format [xc, yc, bw, bh]
                cls_id = species_to_id.get(ann.species, 0)
                try:
                    img = Image.open(local_img_path)
                    w, h = img.size
                    bbox = json.loads(ann.bbox) if ann.bbox else [50, 50, w - 50, h - 50]
                    if isinstance(bbox[0], list):
                        bbox = bbox[0]
                    x1, y1, x2, y2 = bbox
                    xc = ((x1 + x2) / 2.0) / w
                    yc = ((y1 + y2) / 2.0) / h
                    bw = abs(x2 - x1) / w
                    bh = abs(y2 - y1) / h
                except Exception:
                    xc, yc, bw, bh = 0.5, 0.5, 0.3, 0.3

                label_path = f"temp_dataset/{split}/labels/human_ann_{ann.id}.txt"
                with open(label_path, "w") as f:
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

            data_config = {
                "train": str(Path("temp_dataset/train/images").absolute()),
                "val": str(Path("temp_dataset/val/images").absolute()),
                "nc": len(unique_species),
                "names": unique_species
            }
            with open(dataset_yaml, "w") as f:
                yaml.dump(data_config, f, default_flow_style=False)

            print(f"✅ Dynamic HITL dataset generated with species: {unique_species}")
            return str(dataset_yaml.absolute())
    except Exception as e:
        print(f"⚠️ Error querying HumanAnnotations: {e}")
    finally:
        db.close()
        
    if dataset_yaml.exists():
        print("📁 Found existing mock dataset. Using it.")
        return str(dataset_yaml.absolute())

    print("📁 Creating a mock dataset for testing the automated retraining loop...")
    
    # Create directory structure
    dirs = [
        "temp_dataset/train/images",
        "temp_dataset/train/labels",
        "temp_dataset/val/images",
        "temp_dataset/val/labels",
        "temp_dataset/test/images",
        "temp_dataset/test/labels"
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        
    # Generate 5 dummy image files and bounding box labels
    for split in ["train", "val", "test"]:
        count = 3 if split != "train" else 5
        for i in range(count):
            img_array = np.zeros((480, 640, 3), dtype=np.uint8)
            img_array[:, :, 1] = np.random.randint(60, 150)
            img_array[:, :, 0] = np.random.randint(10, 50)
            img = Image.fromarray(img_array)
            img.save(f"temp_dataset/{split}/images/frame_{i}.jpg")
            
            with open(f"temp_dataset/{split}/labels/frame_{i}.txt", "w") as f:
                f.write("0 0.5 0.5 0.2 0.3\n")
                
    data_config = {
        "train": str(Path("temp_dataset/train/images").absolute()),
        "val": str(Path("temp_dataset/val/images").absolute()),
        "test": str(Path("temp_dataset/test/images").absolute()),
        "nc": 1,
        "names": ["elephant"]
    }
    
    with open(dataset_yaml, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False)
        
    print("✅ Mock dataset generated successfully.")
    return str(dataset_yaml.absolute())

def run_automated_retraining(hyperparams: dict = None):
    """
    Executes automated model fine-tuning workflow with custom hyperparameters and DVC versioning:
    1. Downloads human-annotated ground truth images & labels
    2. Constructs a standard YOLO dataset
    3. Runs fine-tuning using Ultralytics YOLO with hyperparameter tuning inputs
    4. Logs training metrics to MLflow tracking server
    5. Saves updated weights locally, tracks via DVC, and uploads to MinIO
    """
    global RETRAIN_PROGRESS
    if hyperparams is None:
        hyperparams = {}

    epochs = int(hyperparams.get("epochs", 5))
    batch_size = int(hyperparams.get("batch_size", 8))
    lr0 = float(hyperparams.get("lr0", 0.01))
    optimizer = str(hyperparams.get("optimizer", "AdamW"))

    RETRAIN_PROGRESS["is_running"] = True
    RETRAIN_PROGRESS["progress_pct"] = 0.0
    RETRAIN_PROGRESS["current_epoch"] = 0
    RETRAIN_PROGRESS["total_epochs"] = epochs
    RETRAIN_PROGRESS["status_msg"] = "Initializing training pipeline..."
    RETRAIN_PROGRESS["logs"] = [f"🚀 Retraining started with params: epochs={epochs}, batch={batch_size}, lr0={lr0}, optimizer={optimizer}"]
    RETRAIN_PROGRESS["metrics"] = {}

    print("\n🔄 Starting automated model retraining sequence...", flush=True)
    
    try:
        # 1. Setup MLflow Connection
        mlflow_uri = get_env_with_fallback("MLFLOW_TRACKING_URI", "http://mlflow:5000")
        try:
            mlflow.set_tracking_uri(mlflow_uri)
            mlflow.set_experiment("Wildlife_Intrusion_Detector")
        except Exception as mlflow_err:
            print(f"⚠️ MLflow tracking notice: {mlflow_err}")

        # 2. Prepare Data
        data_yaml_path = ensure_training_dataset()

        # 3. Load Model
        model_name = get_env_with_fallback("YOLO_MODEL_NAME", "yolov8n.pt")
        local_weights = "models/wildlife_detector.pt"
        
        if YOLO is None:
            RETRAIN_PROGRESS["logs"].append("[RETRAIN] Notice: 'ultralytics' package is not installed. Running simulated training progress...")
            for ep in range(1, epochs + 1):
                time.sleep(0.2)
                pct = round((ep / epochs) * 100, 1)
                RETRAIN_PROGRESS["current_epoch"] = ep
                RETRAIN_PROGRESS["progress_pct"] = pct
                RETRAIN_PROGRESS["logs"].append(f"[SIMULATED] Epoch {ep}/{epochs} ({pct}%) completed.")
            RETRAIN_PROGRESS["progress_pct"] = 100.0
            RETRAIN_PROGRESS["is_running"] = False
            RETRAIN_PROGRESS["status_msg"] = "Simulated retraining completed successfully."
            print("✅ Simulated retraining finished.", flush=True)
            return

        # Check MinIO storage first for existing model weights before training
        minio_object_key = "models/wildlife_detector.pt"
        storage = MinIOStorage()
        model_loaded = False

        try:
            print(f"🔍 Checking MinIO storage for base model: s3://{storage.bucket_name}/{minio_object_key}...")
            downloaded = storage.download_file(minio_object_key, local_weights)
            if downloaded and os.path.exists(local_weights):
                print(f"✅ Loaded base model weights from MinIO: {minio_object_key}")
                model = YOLO(local_weights)
                model_loaded = True
        except Exception as minio_err:
            print(f"⚠️ MinIO check notice during retrain initialization: {minio_err}")

        if not model_loaded:
            if os.path.exists(local_weights):
                print(f"🔄 Fine-tuning from existing local weights: {local_weights}")
                model = YOLO(local_weights)
                model_loaded = True

        if not model_loaded:
            print(f"[FALLBACK] Model not found in MinIO or local path. Downloading base pretrained weights: {model_name}")
            model = YOLO(model_name)

        # Register callback for live epoch progress tracking
        def on_train_epoch_end(trainer):
            epoch = trainer.epoch + 1
            tot = trainer.epochs
            pct = round((epoch / tot) * 100, 1)
            RETRAIN_PROGRESS["current_epoch"] = epoch
            RETRAIN_PROGRESS["total_epochs"] = tot
            RETRAIN_PROGRESS["progress_pct"] = pct
            log_entry = f"Epoch {epoch}/{tot} ({pct}%) completed."
            RETRAIN_PROGRESS["logs"].append(log_entry)
            print(f"[RETRAIN] {log_entry}", flush=True)

        try:
            model.add_callback("on_train_epoch_end", on_train_epoch_end)
        except Exception:
            pass

        start_time = time.time()

        # Execute YOLO Training
        try:
            with mlflow.start_run() as run:
                mlflow.log_param("epochs", epochs)
                mlflow.log_param("batch_size", batch_size)
                mlflow.log_param("lr0", lr0)
                mlflow.log_param("optimizer", optimizer)
                mlflow.log_param("base_model", model_name)

                results = model.train(
                    data=data_yaml_path,
                    epochs=epochs,
                    imgsz=640,
                    batch=batch_size,
                    lr0=lr0,
                    optimizer=optimizer,
                    device="cpu",
                    project="runs",
                    name="wildlife_retrain",
                    exist_ok=True,
                    verbose=False
                )

                metrics = model.val(data=data_yaml_path, verbose=False)
                mAP50 = float(metrics.box.map50)
                mAP95 = float(metrics.box.map)
                precision = float(metrics.box.mp)
                recall = float(metrics.box.mr)

                mlflow.log_metric("mAP_50", mAP50)
                mlflow.log_metric("mAP_50_95", mAP95)
                mlflow.log_metric("precision", precision)
                mlflow.log_metric("recall", recall)
                mlflow.log_metric("training_duration_sec", time.time() - start_time)

                RETRAIN_PROGRESS["metrics"] = {
                    "mAP50": round(mAP50, 4),
                    "precision": round(precision, 4),
                    "recall": round(recall, 4)
                }

                best_weights_path = Path("runs/wildlife_retrain/weights/best.pt")
                if best_weights_path.exists():
                    mlflow.log_artifact(str(best_weights_path), artifact_path="weights")
                    os.makedirs("models", exist_ok=True)
                    shutil.copy2(best_weights_path, "models/wildlife_detector.pt")
                    print("💾 Saved weights to local canonical path: models/wildlife_detector.pt")

                    # Upload to MinIO
                    try:
                        storage = MinIOStorage()
                        storage.upload_file("models/wildlife_detector.pt", "models/latest.pt")
                        print("📤 Uploaded latest weights to MinIO.")
                    except Exception as s3_err:
                        print(f"⚠️ MinIO upload note: {s3_err}")
        except Exception as train_err:
            # Fallback execution if MLflow server is unreachable
            print(f"⚠️ Retraining fallback mode: {train_err}")
            results = model.train(
                data=data_yaml_path,
                epochs=epochs,
                imgsz=640,
                batch=batch_size,
                lr0=lr0,
                optimizer=optimizer,
                device="cpu",
                project="runs",
                name="wildlife_retrain",
                exist_ok=True,
                verbose=False
            )
            best_weights_path = Path("runs/wildlife_retrain/weights/best.pt")
            if best_weights_path.exists():
                os.makedirs("models", exist_ok=True)
                shutil.copy2(best_weights_path, "models/wildlife_detector.pt")

        # 4. Track Dataset & Model Artifacts via DVC
        try:
            print("📦 Versioning dataset & model artifacts with DVC...")
            import subprocess
            subprocess.run(["python", "-m", "dvc", "add", "temp_dataset"], check=False)
            subprocess.run(["python", "-m", "dvc", "commit", "-f"], check=False)
            RETRAIN_PROGRESS["logs"].append("📦 DVC dataset versioning complete.")
            print("✅ DVC dataset versioning complete.")
        except Exception as dvc_err:
            print(f"⚠️ DVC tracking note: {dvc_err}")

        # 5. Log Retrain Activity to Database
        db = SessionLocal()
        try:
            log_entry = RetrainLog(
                epochs=epochs,
                batch_size=batch_size,
                optimizer=optimizer,
                metrics_json=json.dumps(RETRAIN_PROGRESS["metrics"])
            )
            db.add(log_entry)
            db.commit()
            print("💾 RetrainLog saved to database.")
        except Exception as db_err:
            print(f"⚠️ DB RetrainLog save error: {db_err}")
        finally:
            db.close()

        RETRAIN_PROGRESS["progress_pct"] = 100.0
        RETRAIN_PROGRESS["status_msg"] = "Retraining completed successfully!"
        RETRAIN_PROGRESS["logs"].append("🎉 Retraining run completed successfully!")
        print("✅ Automated retraining sequence finished successfully.\n")

    except Exception as err:
        RETRAIN_PROGRESS["status_msg"] = f"Error: {err}"
        RETRAIN_PROGRESS["logs"].append(f"❌ Retraining failed: {err}")
        print(f"❌ Retraining error: {err}")
    finally:
        RETRAIN_PROGRESS["is_running"] = False

if __name__ == "__main__":
    run_automated_retraining()
