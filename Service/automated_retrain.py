import os
import shutil
import time
from pathlib import Path
import numpy as np
from PIL import Image
import yaml
from ultralytics import YOLO
import mlflow
import mlflow.pytorch
import json

from Service.storage import MinIOStorage
from Service.db import SessionLocal, HumanAnnotation

LOCAL_WEIGHTS = "models/wildlife_detector.pt"


def get_class_names():
    """Class names of the production model, so every retrain keeps the same class IDs"""
    with open("data/data.yaml") as f:
        return yaml.safe_load(f)["names"]

def ensure_training_dataset():
    """Checks if a dataset exists. If not, queries HumanAnnotations. If none, generates mock dataset."""
    dataset_yaml = Path("temp_dataset/data.yaml")

    names = get_class_names()

    # If the real merged dataset (built by prepare_dataset.py) exists, use it
    if os.path.exists("data/merged/train/images") and os.path.exists("data/merged/valid/images"):
        print("📁 Found existing real training dataset. Using it for retraining.")
        # Return path to absolute real dataset yaml
        return str(Path("data/data.yaml").absolute())

    print("📁 Checking for Human Annotations in Database...")
    db = SessionLocal()
    try:
        annotations = db.query(HumanAnnotation).all()
        if annotations and len(annotations) > 0:
            print(f"✅ Found {len(annotations)} human annotations. Building HITL dataset...")
            # Create directory structure
            dirs = [
                "temp_dataset/train/images", "temp_dataset/train/labels",
                "temp_dataset/val/images", "temp_dataset/val/labels"
            ]
            for d in dirs:
                os.makedirs(d, exist_ok=True)

            storage = MinIOStorage()
            skipped = 0
            for i, ann in enumerate(annotations):
                if ann.species not in names:
                    skipped += 1
                    continue
                split = "train" if i % 5 != 0 else "val" # 80/20 split
                ext = os.path.splitext(ann.s3_key)[1] or ".jpg"
                img_name = f"human_ann_{ann.id}{ext}"
                local_img_path = f"temp_dataset/{split}/images/{img_name}"

                # Download image from MinIO
                storage.download_file(ann.s3_key, local_img_path)

                # Create YOLO label file with the annotated species' class ID
                bbox = json.loads(ann.bbox) if ann.bbox else [0.5, 0.5, 0.2, 0.3]
                label_path = f"temp_dataset/{split}/labels/human_ann_{ann.id}.txt"
                with open(label_path, "w") as f:
                    f.write(f"{names.index(ann.species)} {bbox[0]} {bbox[1]} {bbox[2]} {bbox[3]}\n")
            if skipped:
                print(f"⚠️ Skipped {skipped} annotations with unknown species (valid: {names})")

            # Create data.yaml
            data_config = {
                "train": str(Path("temp_dataset/train/images").absolute()),
                "val": str(Path("temp_dataset/val/images").absolute()),
                "nc": len(names),
                "names": names
            }
            with open(dataset_yaml, "w") as f:
                yaml.dump(data_config, f, default_flow_style=False)

            print("✅ HITL dataset generated successfully.")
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
            # Create a green-shaded image simulating a forest background
            img_array = np.zeros((480, 640, 3), dtype=np.uint8)
            img_array[:, :, 1] = np.random.randint(60, 150) # random green hue
            img_array[:, :, 0] = np.random.randint(10, 50)
            img = Image.fromarray(img_array)
            img.save(f"temp_dataset/{split}/images/frame_{i}.jpg")

            # Create a YOLO label file (elephant, Centroid X, Centroid Y, Width, Height)
            # Center coordinates: 0.5, 0.5 with width 0.2 and height 0.3
            with open(f"temp_dataset/{split}/labels/frame_{i}.txt", "w") as f:
                f.write(f"{names.index('elephant')} 0.5 0.5 0.2 0.3\n")

    # Create data.yaml
    data_config = {
        "train": str(Path("temp_dataset/train/images").absolute()),
        "val": str(Path("temp_dataset/val/images").absolute()),
        "test": str(Path("temp_dataset/test/images").absolute()),
        "nc": len(names),
        "names": names
    }

    with open(dataset_yaml, "w") as f:
        yaml.dump(data_config, f, default_flow_style=False)

    print("✅ Mock dataset generated successfully.")
    return str(dataset_yaml.absolute())

def run_automated_retraining():
    """Runs the training sequence, logs results to MLflow, and uploads production weights to MinIO"""

    print("\n🔄 Starting automated model retraining sequence...")

    # 1. Setup MLflow Connection
    mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    mlflow.set_tracking_uri(mlflow_uri)
    mlflow.set_experiment("Wildlife_Intrusion_Detector")

    # 2. Prepare Data
    data_yaml_path = ensure_training_dataset()

    # 3. Load Model
    model_name = os.getenv("YOLO_MODEL_NAME", "yolov8n.pt")
    local_weights = LOCAL_WEIGHTS

    # Baseline: score the current production model on the same validation data
    baseline_map50 = None
    if os.path.exists(local_weights):
        baseline = YOLO(local_weights).val(data=data_yaml_path, verbose=False)
        baseline_map50 = float(baseline.box.map50)
        print(f"📏 Production baseline mAP50: {baseline_map50:.4f}")

    if os.path.exists(local_weights):
        print(f"🔄 Fine-tuning from existing canonical weights: {local_weights}")
        model = YOLO(local_weights)
    else:
        print(f"🔄 Initializing training from base pretrained weights: {model_name}")
        model = YOLO(model_name)

    start_time = time.time()

    # Start MLflow Autologging or manual logging
    with mlflow.start_run() as run:
        print(f"📈 MLflow Run Active. ID: {run.info.run_id}")

        # Log basic training parameters
        epochs = 2  # Keep it short (2 epochs) for fast local compose demo execution
        batch_size = 8
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("optimizer", "AdamW")
        mlflow.log_param("base_model", model_name)

        # Train YOLO model
        results = model.train(
            data=data_yaml_path,
            epochs=epochs,
            imgsz=640,
            batch=batch_size,
            device="cpu", # CPU execution inside Docker container
            project="runs",
            name="wildlife_retrain",
            exist_ok=True,
            verbose=False
        )

        # Extract validation metrics
        metrics = model.val(data=data_yaml_path, verbose=False)
        mAP50 = float(metrics.box.map50)
        mAP95 = float(metrics.box.map)
        precision = float(metrics.box.mp)
        recall = float(metrics.box.mr)

        # Log metrics to MLflow
        mlflow.log_metric("mAP_50", mAP50)
        mlflow.log_metric("mAP_50_95", mAP95)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall", recall)
        mlflow.log_metric("training_duration_sec", time.time() - start_time)

        print(f"📊 Training Complete. Metrics: mAP50={mAP50:.4f}, Precision={precision:.4f}, Recall={recall:.4f}")

        # Log trained model weights as an artifact in MLflow
        # Use the real save dir: ultralytics may nest it (e.g. runs/detect/runs/...)
        best_weights_path = Path(results.save_dir) / "weights" / "best.pt"
        if best_weights_path.exists():
            mlflow.log_artifact(str(best_weights_path), artifact_path="weights")

            # 4. Safe Deployment / Gate Check: only replace production if the new model
            #    keeps the same classes and is at least as accurate as the current one
            new_names = list(YOLO(str(best_weights_path)).names.values())
            if new_names != get_class_names():
                print(f"🛑 Gate failed: model classes {new_names} don't match data/data.yaml. Not deploying.")
                return
            if baseline_map50 is not None and mAP50 < baseline_map50:
                print(f"🛑 Gate failed: mAP50 {mAP50:.4f} < production {baseline_map50:.4f}. Not deploying.")
                mlflow.set_tag("deployed", "false")
                return
            mlflow.set_tag("deployed", "true")
            print("🛡️ Validation check passed. Preparing production deployment...")

            # Copy to local canonical weights folder
            os.makedirs("models", exist_ok=True)
            shutil.copy2(best_weights_path, "models/wildlife_detector.pt")
            print("💾 Saved weights to local canonical path: models/wildlife_detector.pt")

            # Upload new weights to MinIO as models/latest.pt
            storage = MinIOStorage()
            storage.upload_file("models/wildlife_detector.pt", "models/latest.pt")
            print("📤 Uploaded latest weights to MinIO. Workers will detect and hot-reload.")
        else:
            print("❌ Error: best.pt weights file not found after training.")

    print("✅ Automated retraining sequence finished successfully.\n")

if __name__ == "__main__":
    run_automated_retraining()
