"""
Trainer service: executes queued RetrainJobs (one at a time) and decides when to retrain on its own.

Auto-retrain policy (AUTO_RETRAIN_ENABLED=true), checked every RETRAIN_CHECK_INTERVAL seconds,
only when no job is queued/running and the last job finished more than RETRAIN_COOLDOWN_HOURS ago:
  * auto:annotations  - at least RETRAIN_THRESHOLD new human labels since the last retrain
  * auto:performance  - online F1 of the production model (vs. human ground truth, last
                        EVAL_WINDOW_HOURS) fell below PERFORMANCE_F1_THRESHOLD with at least
                        MIN_EVAL_SAMPLES matched boxes, and there are MIN_NEW_LABELS new labels to learn from
Auto jobs always fine-tune the current production model and are promoted only if they pass the gate.

Run a single replica (training is heavy; give it a bigger / GPU node instead of more replicas).
Jobs are claimed with SELECT ... FOR UPDATE SKIP LOCKED, so a second replica would still be safe.
"""
import json
import signal
import socket
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

from prometheus_client import Counter, Gauge, start_http_server

from Service.automated_retrain import run_retraining
from Service.config_utils import get_env_with_fallback
from Service.db import RetrainJob, SessionLocal, get_new_annotations_count, init_db
from Service.evaluation import online_performance
from Service.model_registry import ModelRegistry
from Service.storage import MinIOStorage

RETRAIN_JOBS = Counter("retrain_jobs_total", "Finished retraining jobs", ["status", "trigger"])
RETRAIN_RUNNING = Gauge("retrain_job_running", "1 while a retraining job is executing")
RETRAIN_DURATION = Gauge("retrain_last_duration_seconds", "Duration of the last finished retraining job")
RETRAIN_CANDIDATE = Gauge("retrain_last_candidate_metric", "Offline metrics of the last candidate model", ["metric"])
RETRAIN_BASELINE = Gauge("retrain_last_baseline_metric", "Offline metrics of production at the last retrain", ["metric"])
PRODUCTION_METRIC = Gauge("production_model_offline_metric", "Offline validation metrics of the production model", ["metric"])
PRODUCTION_INFO = Gauge("production_model_info", "Production model version (value is always 1)", ["version"])
NEW_LABELS = Gauge("hitl_new_labels_since_retrain", "Human labels not yet used for training")
AUTO_TRIGGERS = Counter("retrain_auto_triggers_total", "Auto-retrain decisions", ["reason"])


class Trainer:
    def __init__(self):
        init_db()
        self.check_interval = get_env_with_fallback("RETRAIN_CHECK_INTERVAL", 300, int)
        self.auto_enabled = get_env_with_fallback("AUTO_RETRAIN_ENABLED", "true", bool)
        self.threshold = get_env_with_fallback("RETRAIN_THRESHOLD", 50, int)
        self.cooldown_hours = get_env_with_fallback("RETRAIN_COOLDOWN_HOURS", 6, float)
        self.f1_threshold = get_env_with_fallback("PERFORMANCE_F1_THRESHOLD", 0.6, float)
        self.min_eval_samples = get_env_with_fallback("MIN_EVAL_SAMPLES", 30, int)
        self.min_new_labels = get_env_with_fallback("MIN_NEW_LABELS", 10, int)
        self.eval_window = get_env_with_fallback("EVAL_WINDOW_HOURS", 168, int)
        self.stale_minutes = get_env_with_fallback("JOB_STALE_MINUTES", 15, int)
        self.auto_params = json.loads(get_env_with_fallback("AUTO_RETRAIN_PARAMS", "{}"))
        self.registry = ModelRegistry(MinIOStorage())
        self.last_check = 0.0
        self.running = True

    # ---- job queue -----------------------------------------------------------------------

    def fail_stale_jobs(self):
        """A job whose trainer died stops sending heartbeats: mark it failed so a new one can run"""
        db = SessionLocal()
        try:
            cutoff = datetime.utcnow() - timedelta(minutes=self.stale_minutes)
            for job in db.query(RetrainJob).filter(RetrainJob.status == "running").all():
                if (job.heartbeat_at or job.started_at or job.created_at) < cutoff:
                    job.status, job.finished_at = "failed", datetime.utcnow()
                    job.status_msg = "Trainer stopped responding (heartbeat lost)"
                    job.logs = (job.logs or "") + "Marked failed: heartbeat lost\n"
            db.commit()
        finally:
            db.close()

    def claim_next_job(self):
        db = SessionLocal()
        try:
            job = (db.query(RetrainJob).filter(RetrainJob.status == "queued")
                   .order_by(RetrainJob.created_at).with_for_update(skip_locked=True).first())
            if not job:
                db.rollback()
                return None
            if job.cancel_requested:
                job.status, job.finished_at, job.status_msg = "cancelled", datetime.utcnow(), "Cancelled before start"
                db.commit()
                return None
            job.status, job.started_at = "running", datetime.utcnow()
            job.heartbeat_at, job.worker = datetime.utcnow(), socket.gethostname()
            db.commit()
            return job.id
        finally:
            db.close()

    def _heartbeat(self, job_id, done):
        """Epochs can take long on CPU: keep the job's heartbeat fresh from a side thread"""
        while not done.wait(60):
            db = SessionLocal()
            try:
                job = db.get(RetrainJob, job_id)
                if job and job.status == "running":
                    job.heartbeat_at = datetime.utcnow()
                    db.commit()
            except Exception:
                db.rollback()
            finally:
                db.close()

    def execute(self, job_id):
        RETRAIN_RUNNING.set(1)
        started = time.time()
        done = threading.Event()
        threading.Thread(target=self._heartbeat, args=(job_id, done), daemon=True).start()
        try:
            run_retraining(job_id)
        finally:
            done.set()
            RETRAIN_RUNNING.set(0)
            RETRAIN_DURATION.set(time.time() - started)
            db = SessionLocal()
            try:
                job = db.get(RetrainJob, job_id)
                RETRAIN_JOBS.labels(status=job.status, trigger=job.trigger).inc()
                for k, v in json.loads(job.metrics_json or "{}").items():
                    if isinstance(v, (int, float)):
                        RETRAIN_CANDIDATE.labels(metric=k).set(v)
                for k, v in json.loads(job.baseline_metrics_json or "{}").items():
                    if isinstance(v, (int, float)):
                        RETRAIN_BASELINE.labels(metric=k).set(v)
            finally:
                db.close()

    # ---- auto policy -----------------------------------------------------------------------

    def auto_retrain_reason(self, db):
        if db.query(RetrainJob).filter(RetrainJob.status.in_(["queued", "running"])).count():
            return None
        last = db.query(RetrainJob).order_by(RetrainJob.created_at.desc()).first()
        if last and last.created_at > datetime.utcnow() - timedelta(hours=self.cooldown_hours):
            return None

        new_labels = get_new_annotations_count(db)
        if new_labels >= self.threshold:
            return "auto:annotations", f"{new_labels} new human labels (threshold {self.threshold})"

        pointer = self.registry.get_production() or {}
        perf = online_performance(db, model_version=pointer.get("version"), hours=self.eval_window)
        samples = perf["tp"] + perf["fp"] + perf["fn"]
        if samples >= self.min_eval_samples and perf["f1"] < self.f1_threshold and new_labels >= self.min_new_labels:
            return "auto:performance", (f"online F1 {perf['f1']:.3f} < {self.f1_threshold} over {samples} boxes, "
                                        f"{new_labels} new labels")
        return None

    def check_auto_retrain(self):
        db = SessionLocal()
        try:
            NEW_LABELS.set(get_new_annotations_count(db))
            self.publish_production_metrics()
            if not self.auto_enabled:
                return
            decision = self.auto_retrain_reason(db)
            if not decision:
                return
            trigger, why = decision
            job = RetrainJob(trigger=trigger, requested_by="auto-policy", base_model="auto",
                             params_json=json.dumps(self.auto_params), auto_promote=True,
                             status_msg="Queued", logs=f"Auto-triggered: {why}\n")
            db.add(job)
            db.commit()
            AUTO_TRIGGERS.labels(reason=trigger).inc()
            print(f"🤖 Auto-retrain queued (job #{job.id}): {why}")
        finally:
            db.close()

    def publish_production_metrics(self):
        try:
            pointer = self.registry.get_production()
            if not pointer:
                return
            PRODUCTION_INFO.clear()
            PRODUCTION_INFO.labels(version=pointer["version"]).set(1)
            meta = self.registry.get(pointer["version"]) or {}
            for k, v in (meta.get("metrics") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    PRODUCTION_METRIC.labels(metric=k).set(v)
        except Exception as e:
            print(f"⚠️ Registry metrics notice: {e}")

    # ---- main loop -------------------------------------------------------------------------

    def stop(self, *_):
        print("🛑 Trainer shutdown requested.")
        self.running = False

    def run(self):
        port = get_env_with_fallback("TRAINER_METRICS_PORT", 9101, int)
        start_http_server(port)
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        print(f"🏋️ Trainer ready (metrics on :{port}, auto-retrain={'on' if self.auto_enabled else 'off'})")

        while self.running:
            self.fail_stale_jobs()
            if time.time() - self.last_check >= self.check_interval:
                self.last_check = time.time()
                try:
                    self.check_auto_retrain()
                except Exception as e:
                    print(f"⚠️ Auto-retrain check failed: {e}")
            job_id = self.claim_next_job()
            if job_id:
                print(f"🏃 Running retrain job #{job_id}")
                self.execute(job_id)
                self.last_check = 0  # refresh metrics right after a job
            else:
                time.sleep(3)


if __name__ == "__main__":
    Trainer().run()
