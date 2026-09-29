"""
Seed / update object storage (MinIO locally, S3 on AWS):

  python Service/upload_model_to_minio.py [weights.pt] [--no-promote] [--notes "..."]
      Registers the weights in the model registry and (by default) makes them the production model.
      Use this once with Santhosh's trained 14-class model (LatestModel/wildlife_detector.pt) - it becomes
      the base model every retrain starts from. Skips registration if the same file is already registered.

  python Service/upload_model_to_minio.py --dataset data/merged
      Uploads the base training dataset (output of prepare_dataset.py) to datasets/merged/ so the
      trainer running on EKS can use it for replay.

  python Service/upload_model_to_minio.py --if-empty [weights.pt]
      Only seed when the registry has no production model yet (used by the docker-compose seed job).
"""
import argparse
import os
import sys

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from Service.model_registry import ModelRegistry, _sha256, expected_class_names, model_class_names
from Service.storage import MinIOStorage


def checkpoint_metrics(weights):
    """Validation metrics ultralytics stored in the checkpoint when it was trained"""
    try:
        import torch
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        tm = ckpt.get("train_metrics") or {}
        m = {"mAP50": tm.get("metrics/mAP50(B)"), "mAP50_95": tm.get("metrics/mAP50-95(B)"),
             "precision": tm.get("metrics/precision(B)"), "recall": tm.get("metrics/recall(B)")}
        m = {k: round(float(v), 4) for k, v in m.items() if v is not None}
        if "precision" in m and "recall" in m and m["precision"] + m["recall"]:
            m["f1"] = round(2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]), 4)
        m["trained_with_ultralytics"] = ckpt.get("version")
        m["trained_at"] = ckpt.get("date")
        return m
    except Exception as e:
        print(f"⚠️ Could not read training metrics from {weights}: {e}")
        return {}


def seed_model(storage, weights, promote=True, notes="", if_empty=False):
    registry = ModelRegistry(storage)
    if if_empty and registry.get_production():
        print(f"✅ Registry already has production model {registry.get_production()['version']}; nothing to do.")
        return True
    if not os.path.exists(weights):
        print(f"❌ Weights file '{weights}' does not exist.")
        return False

    from ultralytics import YOLO
    names = model_class_names(YOLO(weights))
    expected = expected_class_names()
    if names != expected:
        print(f"❌ {weights} has classes {names}\n   but data/data.yaml expects {expected}.\n"
              "   Use the 14-class model trained with train.py on data/merged.")
        return False

    digest = _sha256(weights)
    existing = next((m for m in registry.list_versions() if m.get("sha256") == digest), None)
    meta = existing or registry.register(weights, names, source="seed", metrics=checkpoint_metrics(weights),
                                         notes=notes or f"Seeded from {os.path.basename(weights)}")
    if existing:
        print(f"ℹ️ Same weights already registered as {existing['version']}")
    if promote:
        registry.promote(meta["version"], promoted_by="seed-script", reason="initial / manual seed")
    print(f"✅ Model {meta['version']} ready{' and in production' if promote else ''}.")
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="?", default="LatestModel/wildlife_detector.pt")
    parser.add_argument("--no-promote", action="store_true")
    parser.add_argument("--if-empty", action="store_true")
    parser.add_argument("--notes", default="")
    parser.add_argument("--dataset", help="Local dataset folder to upload (e.g. data/merged)")
    parser.add_argument("--dataset-prefix", default=os.getenv("BASE_DATASET_S3_PREFIX", "datasets/merged/"))
    args = parser.parse_args()

    storage = MinIOStorage()
    if args.dataset:
        count = storage.upload_dir(args.dataset, args.dataset_prefix)
        print(f"✅ Uploaded {count} files from {args.dataset} to s3://{storage.bucket_name}/{args.dataset_prefix}")
        return
    ok = seed_model(storage, args.weights, promote=not args.no_promote, notes=args.notes, if_empty=args.if_empty)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
