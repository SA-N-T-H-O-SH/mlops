"""
Model registry stored in object storage (MinIO locally, S3 on AWS).

    models/registry/<version>/model.pt     weights
    models/registry/<version>/meta.json    metrics, classes, lineage
    models/production.json                 pointer to the version every worker must serve

Workers poll the small production pointer and hot-reload when it changes, so a promotion
(or rollback) reaches every replica within MODEL_POLL_INTERVAL seconds without restarts.
"""
import hashlib
import os
import uuid
from datetime import datetime
from pathlib import Path

import yaml

REGISTRY_PREFIX = "models/registry"
PRODUCTION_POINTER = "models/production.json"
DATA_YAML = Path(__file__).resolve().parent.parent / "data" / "data.yaml"

# Retraining options shared by the console (UI / API validation) and the trainer.
# The class list is fixed (data/data.yaml): retraining only fine-tunes existing 14-class models,
# so there is no "start from generic pretrained weights" option that could change the classes.
DEFAULT_PARAMS = {"epochs": 10, "batch_size": 8, "lr0": 0.001, "optimizer": "AdamW",
                  "imgsz": 640, "patience": 5, "freeze": 0, "replay_max_images": 2000}


def expected_class_names():
    """Class list of the production model family (Santhosh's 14-class wildlife dataset).
    Every model served or promoted must have exactly these classes, in this order."""
    with open(DATA_YAML, encoding="utf-8") as f:
        return list(yaml.safe_load(f)["names"])


def model_class_names(model):
    names = model.names
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


def new_version_id():
    return f"v{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelRegistry:
    def __init__(self, storage):
        self.storage = storage

    def _key(self, version, name):
        return f"{REGISTRY_PREFIX}/{version}/{name}"

    def list_versions(self):
        production = (self.get_production() or {}).get("version")
        versions = []
        for key in self.storage.list_keys(f"{REGISTRY_PREFIX}/"):
            if key.endswith("/meta.json"):
                meta = self.storage.get_json(key, {})
                if meta:
                    meta["is_production"] = meta.get("version") == production
                    versions.append(meta)
        versions.sort(key=lambda m: m.get("created_at", ""), reverse=True)
        return versions

    def get(self, version):
        return self.storage.get_json(self._key(version, "meta.json"))

    def register(self, local_path, class_names, source, parent_version=None, metrics=None,
                 notes="", job_id=None, mlflow_run_id=None, version=None):
        if list(class_names) != expected_class_names():
            raise ValueError(f"Refusing to register a model with classes {list(class_names)}; "
                             f"the class list is fixed to data/data.yaml {expected_class_names()}")
        version = version or new_version_id()
        meta = {
            "version": version,
            "created_at": datetime.utcnow().isoformat(),
            "source": source,                 # seed | retrain
            "parent_version": parent_version,
            "class_names": list(class_names),
            "metrics": metrics or {},
            "notes": notes,
            "job_id": job_id,
            "mlflow_run_id": mlflow_run_id,
            "sha256": _sha256(local_path),
            "size_bytes": os.path.getsize(local_path),
            "model_key": self._key(version, "model.pt"),
        }
        self.storage.s3.upload_file(str(local_path), self.storage.bucket_name, meta["model_key"])
        self.storage.put_json(meta, self._key(version, "meta.json"))
        print(f"🗂️ Registered model {version} ({source})")
        return meta

    def get_production(self):
        return self.storage.get_json(PRODUCTION_POINTER)

    def promote(self, version, promoted_by="system", reason=""):
        meta = self.get(version)
        if not meta:
            raise ValueError(f"Unknown model version: {version}")
        if meta.get("class_names") != expected_class_names():
            raise ValueError(f"Model {version} classes {meta.get('class_names')} do not match data/data.yaml")
        current = self.get_production() or {}
        history = ([{"version": current["version"], "promoted_at": current.get("promoted_at")}]
                   if current.get("version") else []) + current.get("history", [])
        pointer = {
            "version": version,
            "model_key": meta["model_key"],
            "sha256": meta.get("sha256"),
            "promoted_at": datetime.utcnow().isoformat(),
            "promoted_by": promoted_by,
            "reason": reason,
            "previous_version": current.get("version"),
            "history": history[:20],
        }
        self.storage.put_json(pointer, PRODUCTION_POINTER)
        print(f"🚀 Promoted model {version} to production ({reason or 'no reason given'})")
        return pointer

    def download(self, version, dest_dir="models/cache"):
        """Downloads weights once per version; returns the local path"""
        meta = self.get(version)
        if not meta:
            raise ValueError(f"Unknown model version: {version}")
        dest = Path(dest_dir) / version / "model.pt"
        if not dest.exists() or (meta.get("sha256") and _sha256(dest) != meta["sha256"]):
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".part")
            self.storage.s3.download_file(self.storage.bucket_name, meta["model_key"], str(tmp))
            os.replace(tmp, dest)
        return str(dest)
