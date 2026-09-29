"""
Retraining pipeline executed by the trainer service for one RetrainJob.

 1. Resolve the base model   'auto' = current production version (Santhosh's 14-class model until a
                             retrain is promoted) or a specific registry version. The 14 classes of
                             data/data.yaml are fixed: retraining never adds, removes or reorders classes.
 2. Build the dataset        human (HITL) labels + a replay sample of the base dataset (data/merged,
                             or synced from S3) so the model learns new cases without forgetting old ones.
 3. Baseline                 score the production model on the same validation set.
 4. Fine-tune                live progress is written to the job row (visible from every console replica).
 5. Gate                     same 14 classes and mAP50 >= production - PROMOTION_TOLERANCE.
 6. Register + promote       candidate goes to the registry; promoted automatically if the gate passes
                             and auto_promote is on. Workers hot-reload it within MODEL_POLL_INTERVAL.
Everything is logged to MLflow when the tracking server is reachable.
"""
import hashlib
import json
import os
import random
import shutil
import socket
import tempfile
import time
import traceback
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

from PIL import Image

from Service.config_utils import get_env_with_fallback
from Service.db import HumanAnnotation, RetrainJob, SessionLocal
from Service.model_registry import DEFAULT_PARAMS, ModelRegistry, expected_class_names, model_class_names
from Service.storage import MinIOStorage

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import mlflow
except ImportError:
    mlflow = None



class JobCancelled(Exception):
    pass


class JobReporter:
    """Writes progress, logs and heartbeats of a job to the database"""

    def __init__(self, job_id):
        self.job_id = job_id

    def update(self, log=None, **fields):
        db = SessionLocal()
        try:
            job = db.get(RetrainJob, self.job_id)
            for key, value in fields.items():
                setattr(job, key, value)
            if log:
                stamped = f"[{datetime.utcnow().strftime('%H:%M:%S')}] {log}"
                job.logs = ((job.logs or "") + stamped + "\n")[-20000:]
                print(f"[RETRAIN #{self.job_id}] {log}", flush=True)
            job.heartbeat_at = datetime.utcnow()
            db.commit()
            return bool(job.cancel_requested)
        finally:
            db.close()


def _split_for(key, val_ratio=0.2):
    """Deterministic split so a frame never moves between train and val across retrains"""
    return "val" if int(hashlib.md5(key.encode()).hexdigest(), 16) % 100 < val_ratio * 100 else "train"


def _list_images(folder):
    folder = Path(folder)
    if not folder.exists():
        return []
    return sorted(str(p.resolve()) for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"})


def locate_base_dataset(storage, reporter):
    """data/merged from Santhosh's prepare_dataset.py: local folder (compose mounts ./data),
    otherwise synced from s3://<bucket>/<BASE_DATASET_S3_PREFIX> (EKS)."""
    local = Path(get_env_with_fallback("BASE_DATASET_DIR", "data/merged"))
    if (local / "train" / "images").exists():
        return local
    prefix = get_env_with_fallback("BASE_DATASET_S3_PREFIX", "datasets/merged/")
    cache = Path(get_env_with_fallback("DATASET_CACHE_DIR", "/tmp/wildlife-datasets")) / "merged"
    try:
        count = storage.download_prefix(prefix, str(cache))
        if (cache / "train" / "images").exists():
            reporter.update(log=f"Synced base dataset from s3 prefix '{prefix}' ({count} new files)")
            return cache
    except Exception as e:
        reporter.update(log=f"Base dataset sync skipped: {e}")
    return None


def build_hitl_dataset(storage, names, work_dir, reporter):
    """Human ground truth -> YOLO images/labels under work_dir/hitl/{train,val}"""
    db = SessionLocal()
    try:
        annotations = db.query(HumanAnnotation).all()
    finally:
        db.close()

    by_frame = {}
    skipped = 0
    for ann in annotations:
        if ann.species not in names:
            skipped += 1
            continue
        by_frame.setdefault(ann.s3_key, []).append(ann)

    counts = {"train": 0, "val": 0}
    for s3_key, anns in by_frame.items():
        split = _split_for(s3_key)
        stem = hashlib.md5(s3_key.encode()).hexdigest()[:16]
        img_path = work_dir / "hitl" / split / "images" / f"{stem}{Path(s3_key).suffix or '.jpg'}"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        if not storage.download_file(s3_key, str(img_path)):
            continue
        with Image.open(img_path) as img:
            w, h = img.size
        lines = []
        for ann in anns:
            try:
                x1, y1, x2, y2 = [float(v) for v in json.loads(ann.bbox)[:4]]
            except Exception:
                continue
            x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
            y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{names.index(ann.species)} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        label_path = work_dir / "hitl" / split / "labels" / f"{stem}.txt"
        label_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.write_text("\n".join(lines) + ("\n" if lines else ""))
        counts[split] += 1

    reporter.update(log=f"HITL dataset: {counts['train']} train / {counts['val']} val frames "
                        f"({skipped} labels with unknown species skipped)")
    return counts


def build_dataset(storage, names, params, work_dir, reporter):
    hitl = build_hitl_dataset(storage, names, work_dir, reporter)
    base = locate_base_dataset(storage, reporter)

    hitl_train = _list_images(work_dir / "hitl" / "train" / "images")
    hitl_val = _list_images(work_dir / "hitl" / "val" / "images")
    base_train = _list_images(base / "train" / "images") if base else []
    base_val = _list_images(base / "valid" / "images") if base else []

    # Without a base validation set, make sure the human labels still provide one
    if not base_val and not hitl_val and len(hitl_train) >= 2:
        n_val = max(1, len(hitl_train) // 5)
        hitl_train, hitl_val = hitl_train[:-n_val], hitl_train[-n_val:]
        reporter.update(log=f"No base dataset: holding out {n_val} human-labelled frame(s) for validation")

    rng = random.Random(42)
    replay = int(params["replay_max_images"])
    if len(base_train) > replay:
        base_train = rng.sample(base_train, replay)
    if len(base_val) > max(replay // 4, 200):
        base_val = rng.sample(base_val, max(replay // 4, 200))

    # Oversample the (usually few) human-corrected frames so they matter next to the replay set
    oversample = max(1, min(10, len(base_train) // max(len(hitl_train), 1) // 5)) if hitl_train else 1
    train = hitl_train * oversample + base_train
    val = hitl_val + base_val
    if not train or not val:
        raise RuntimeError("Not enough training data: need human labels and/or the base dataset "
                           "(data/merged locally, or BASE_DATASET_S3_PREFIX in object storage).")

    (work_dir / "train.txt").write_text("\n".join(train) + "\n")
    (work_dir / "val.txt").write_text("\n".join(val) + "\n")
    data_yaml = work_dir / "data.yaml"
    data_yaml.write_text(json.dumps({"train": str(work_dir / "train.txt"), "val": str(work_dir / "val.txt"),
                                     "nc": len(names), "names": names}))
    stats = {"hitl_train": len(hitl_train), "hitl_val": len(hitl_val), "hitl_oversample": oversample,
             "base_train": len(base_train), "base_val": len(base_val), "base_dataset": str(base) if base else None}
    reporter.update(log=f"Dataset ready: {len(train)} train / {len(val)} val images {stats}")
    return str(data_yaml), stats


def resolve_base_model(registry, base_model, reporter, work_dir):
    """Returns (local_weights, resolved_version_or_name)"""
    if base_model in (None, "", "auto"):
        pointer = registry.get_production()
        if not pointer:
            raise RuntimeError("No production model in the registry. Seed it with Service/upload_model_to_minio.py")
        version = pointer["version"]
        reporter.update(log=f"Base model: auto -> current production {version}")
        return registry.download(version), version
    reporter.update(log=f"Base model: registry version {base_model}")
    return registry.download(base_model), base_model


def _metrics(result):
    box = result.box
    precision, recall = float(box.mp), float(box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"mAP50": round(float(box.map50), 4), "mAP50_95": round(float(box.map), 4),
            "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def _mlflow_run(job_id):
    if mlflow is None:
        return nullcontext(None)
    uri = get_env_with_fallback("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    try:
        host = uri.split("://", 1)[-1].split("/", 1)[0]
        h, p = (host.split(":") + ["80"])[:2]
        socket.create_connection((h, int(p)), timeout=2).close()
        mlflow.set_tracking_uri(uri)
        mlflow.set_experiment("Wildlife_Intrusion_Detector")
        return mlflow.start_run(run_name=f"retrain-job-{job_id}")
    except Exception as e:
        print(f"⚠️ MLflow unavailable, continuing without tracking: {e}")
        return nullcontext(None)


def run_retraining(job_id):
    reporter = JobReporter(job_id)
    db = SessionLocal()
    try:
        job = db.get(RetrainJob, job_id)
        params = {**DEFAULT_PARAMS, **json.loads(job.params_json or "{}")}
        base_model, auto_promote = job.base_model, job.auto_promote
    finally:
        db.close()

    if YOLO is None:
        reporter.update(status="failed", status_msg="ultralytics not installed", finished_at=datetime.utcnow())
        return

    work_dir = Path(tempfile.mkdtemp(prefix=f"retrain-{job_id}-"))
    started = time.time()
    try:
        reporter.update(status="running", started_at=datetime.utcnow(), status_msg="Preparing data",
                        total_epochs=int(params["epochs"]), worker=socket.gethostname(),
                        log=f"Retraining started with params {params}")
        storage = MinIOStorage()
        registry = ModelRegistry(storage)
        names = expected_class_names()

        weights, resolved = resolve_base_model(registry, base_model, reporter, work_dir)
        reporter.update(resolved_base_version=resolved)
        data_yaml, data_stats = build_dataset(storage, names, params, work_dir, reporter)

        # Baseline: current production model on the same validation data
        baseline = {}
        pointer = registry.get_production()
        if pointer:
            reporter.update(status_msg="Scoring production baseline")
            prod = YOLO(registry.download(pointer["version"]))
            baseline = _metrics(prod.val(data=data_yaml, verbose=False, plots=False,
                                         project=str(work_dir), name="baseline"))
            baseline["version"] = pointer["version"]
            reporter.update(baseline_metrics_json=json.dumps(baseline),
                            log=f"Production baseline {pointer['version']}: {baseline}")

        model = YOLO(weights)

        def on_epoch_end(trainer):
            epoch, total = trainer.epoch + 1, trainer.epochs
            loss = getattr(trainer, "tloss", None)
            loss_txt = f", loss={float(loss.sum()):.4f}" if loss is not None and hasattr(loss, "sum") else ""
            cancel = reporter.update(current_epoch=epoch, total_epochs=total,
                                     progress_pct=round(10 + 80 * epoch / total, 1),
                                     status_msg=f"Training epoch {epoch}/{total}",
                                     log=f"Epoch {epoch}/{total} completed{loss_txt}")
            if cancel:
                trainer.stop = True

        model.add_callback("on_train_epoch_end", on_epoch_end)
        device = get_env_with_fallback("TRAIN_DEVICE", "cpu")

        with _mlflow_run(job_id) as run:
            if run is not None:
                mlflow.log_params({**params, "base_model": resolved, "job_id": job_id, **data_stats})
                reporter.update(mlflow_run_id=run.info.run_id)

            reporter.update(status_msg="Training", progress_pct=10.0)
            results = model.train(
                data=data_yaml, epochs=int(params["epochs"]), imgsz=int(params["imgsz"]),
                batch=int(params["batch_size"]), lr0=float(params["lr0"]), optimizer=str(params["optimizer"]),
                patience=int(params["patience"]), freeze=int(params["freeze"]) or None, device=device,
                project=str(work_dir), name="train", exist_ok=True, verbose=False, plots=False,
                workers=get_env_with_fallback("TRAIN_DATALOADER_WORKERS", 2, int),
            )
            if reporter.update():  # returns True when a cancel was requested during training
                raise JobCancelled()

            save_dir = getattr(getattr(model, "trainer", None), "save_dir", None) or results.save_dir
            best = Path(save_dir) / "weights" / "best.pt"
            if not best.exists():
                raise RuntimeError("best.pt not produced by training")

            reporter.update(status_msg="Evaluating candidate", progress_pct=92.0)
            candidate_model = YOLO(str(best))
            candidate = _metrics(candidate_model.val(data=data_yaml, verbose=False, plots=False,
                                                     project=str(work_dir), name="candidate"))
            reporter.update(metrics_json=json.dumps(candidate), log=f"Candidate metrics: {candidate}")

            # Promotion gate
            tolerance = get_env_with_fallback("PROMOTION_TOLERANCE", 0.0, float)
            reasons = []
            if model_class_names(candidate_model) != names:
                reasons.append("classes differ from data/data.yaml")
            # Both the loose (mAP50) and the strict box-quality metric (mAP50-95) must hold up
            for metric in ("mAP50", "mAP50_95"):
                if baseline and candidate[metric] < baseline[metric] - tolerance:
                    reasons.append(f"{metric} {candidate[metric]} < production {baseline[metric]} - {tolerance}")
            gate_passed = not reasons

            meta = registry.register(
                str(best), model_class_names(candidate_model), source="retrain", parent_version=resolved,
                metrics={**candidate, "baseline": baseline, "gate_passed": gate_passed, "gate_reasons": reasons},
                job_id=job_id, mlflow_run_id=run.info.run_id if run is not None else None,
                notes=f"Job #{job_id}; {data_stats['hitl_train'] + data_stats['hitl_val']} human-labelled frames")

            promoted = False
            if gate_passed and auto_promote:
                registry.promote(meta["version"], promoted_by=f"retrain-job-{job_id}",
                                 reason=f"auto: mAP50 {candidate['mAP50']} vs {baseline.get('mAP50')}")
                promoted = True

            if run is not None:
                mlflow.log_metrics({f"candidate_{k}": v for k, v in candidate.items()})
                mlflow.log_metrics({f"baseline_{k}": v for k, v in baseline.items() if isinstance(v, (int, float))})
                mlflow.log_metric("training_duration_sec", time.time() - started)
                mlflow.set_tags({"model_version": meta["version"], "gate_passed": gate_passed, "deployed": promoted})
                mlflow.log_artifact(str(best), artifact_path="weights")

        if gate_passed:
            msg = (f"Model {meta['version']} promoted to production" if promoted
                   else f"Model {meta['version']} passed the gate (manual promotion required)")
            status = "succeeded"
        else:
            msg = f"Model {meta['version']} rejected by gate: {'; '.join(reasons)}"
            status = "rejected"
        reporter.update(status=status, status_msg=msg, candidate_version=meta["version"], promoted=promoted,
                        progress_pct=100.0, finished_at=datetime.utcnow(), log=msg)

    except JobCancelled:
        reporter.update(status="cancelled", status_msg="Cancelled by user", finished_at=datetime.utcnow(),
                        log="Job cancelled")
    except Exception as err:
        reporter.update(status="failed", status_msg=f"Error: {err}", finished_at=datetime.utcnow(),
                        log=f"Retraining failed: {err}\n{traceback.format_exc()}")
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    # Manual one-off run (e.g. `dvc repro` or debugging): queue a job and execute it in-process
    from Service.db import init_db
    init_db()
    session = SessionLocal()
    new_job = RetrainJob(trigger="manual", requested_by="cli", base_model=os.getenv("BASE_MODEL", "auto"),
                         params_json=json.dumps({}), auto_promote=os.getenv("AUTO_PROMOTE", "true") == "true")
    session.add(new_job)
    session.commit()
    job_id = new_job.id
    session.close()
    run_retraining(job_id)
