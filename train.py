"""
Wildlife Intrusion Detection - Model Training Script
Trains YOLOv8 on custom wildlife dataset
"""

import os
import shutil
from pathlib import Path
from ultralytics import YOLO
import torch
import yaml

# Load configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

def train_model():
    """Train YOLOv8 model on wildlife dataset"""
    
    # Load a pre-trained YOLOv8 model
    model = YOLO(config['model']['name'])

    device = 0 if torch.cuda.is_available() else 'cpu'
    if device == 'cpu':
        print("⚠️ CUDA is not available in the current PyTorch install, training will run on CPU.")
    
    # Train the model
    results = model.train(
        data='data/data.yaml',          # dataset configuration
        epochs=50,                       # number of epochs
        imgsz=640,                       # image size
        batch=16,                        # batch size (reduce if out of memory)
        device=device,                   # 'cpu' or 'cuda' for GPU
        workers=4,                       # number of data loading workers
        patience=10,                     # early stopping patience
        save=True,                       # save checkpoints
        project='runs/train',             # top-level output directory (avoids runs/detect/runs nesting)
        name='wildlife_detector',        # experiment name
        exist_ok=True,                   # overwrite existing
        pretrained=True,                 # use pretrained weights
        optimizer='auto',                # auto-select optimizer
        lr0=0.01,                        # initial learning rate
        weight_decay=0.0005,             # weight decay
    )
    
    save_dir = Path(results.save_dir)
    best_weights = save_dir / 'weights' / 'best.pt'
    canonical_weights = Path('models') / 'wildlife_detector.pt'
    canonical_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, canonical_weights)

    print(f"✅ Training completed! Model saved to: {save_dir}")
    print(f"✅ Best checkpoint: {best_weights}")
    print(f"✅ Canonical model copy: {canonical_weights}")
    return canonical_weights

def evaluate_model(weights_path):
    """Evaluate trained model on validation set"""
    weights_path = Path(weights_path)
    
    # Fallback: if canonical copy is missing, find weights in runs/
    if not weights_path.exists():
        fallback_paths = [
            Path('runs/train/wildlife_detector/weights/best.pt'),
            Path('runs/detect/runs/train/wildlife_detector/weights/best.pt'),
        ]
        for fp in fallback_paths:
            if fp.exists():
                print(f"⚠️  Canonical weights missing, using fallback: {fp}")
                weights_path = fp
                break
        else:
            raise FileNotFoundError(f"No weights found. Expected: {weights_path}")
    
    model = YOLO(str(weights_path))
    metrics = model.val(data='data/data.yaml')
    
    print(f"📊 mAP50: {metrics.box.map50:.4f}")
    print(f"📊 mAP50-95: {metrics.box.map:.4f}")
    return metrics

if __name__ == '__main__':
    weights_path = train_model()
    evaluate_model(weights_path)