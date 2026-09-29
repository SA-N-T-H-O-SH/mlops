import json
import socket
import time
from datetime import datetime

from sqlalchemy import (Boolean, Column, DateTime, Float, Integer, String, Text, create_engine, inspect,
                        text)
from sqlalchemy.orm import declarative_base, sessionmaker

from Service.config_utils import get_env_with_fallback


def _default_database_url():
    try:
        socket.gethostbyname("db")
        return "postgresql://postgres:postgres@db:5432/wildlife"
    except socket.gaierror:
        return "postgresql://postgres:postgres@127.0.0.1:5432/wildlife"


DATABASE_URL = get_env_with_fallback("DATABASE_URL", _default_database_url())

if DATABASE_URL.startswith("sqlite"):
    engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
else:
    # pre_ping survives RDS failovers / idle connection drops; pool sized per replica
    engine = create_engine(
        DATABASE_URL,
        pool_pre_ping=True,
        pool_size=get_env_with_fallback("DB_POOL_SIZE", 5, int),
        max_overflow=get_env_with_fallback("DB_MAX_OVERFLOW", 10, int),
        pool_recycle=1800,
    )

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def _loads(value, default=None):
    try:
        return json.loads(value) if value else default
    except (TypeError, ValueError):
        return default


def _iso(value):
    return value.isoformat() if value else None


class DetectionEvent(Base):
    """One bounding box predicted by the model on one frame"""
    __tablename__ = "detection_events"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    s3_key = Column(String, index=True)
    camera_id = Column(String, index=True, default="unknown")
    species = Column(String, index=True)
    class_id = Column(Integer)
    confidence = Column(Float, index=True)
    bbox = Column(String)  # JSON "[x1, y1, x2, y2]" in pixels
    alert_triggered = Column(Boolean, default=False, index=True)  # True for wild animals (target classes)
    model_version = Column(String, index=True)
    alert_id = Column(Integer, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": _iso(self.timestamp),
            "s3_key": self.s3_key,
            "camera_id": self.camera_id,
            "species": self.species,
            "class_id": self.class_id,
            "confidence": self.confidence,
            "bbox": _loads(self.bbox),
            "alert_triggered": self.alert_triggered,
            "model_version": self.model_version,
            "alert_id": self.alert_id,
        }


class Alert(Base):
    """One wildlife intrusion alert (one frame with at least one wild animal)"""
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    camera_id = Column(String, index=True, default="unknown")
    s3_key = Column(String, index=True)      # raw frame
    image_key = Column(String)               # annotated snapshot
    species = Column(String, index=True)     # comma separated, sorted
    max_confidence = Column(Float)
    detection_count = Column(Integer, default=1)
    model_version = Column(String)
    status = Column(String, default="active", index=True)  # active | acknowledged
    acknowledged_at = Column(DateTime)
    acknowledged_by = Column(String)

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": _iso(self.created_at),
            "camera_id": self.camera_id,
            "s3_key": self.s3_key,
            "image_key": self.image_key,
            "species": [s for s in (self.species or "").split(",") if s],
            "max_confidence": self.max_confidence,
            "detection_count": self.detection_count,
            "model_version": self.model_version,
            "status": self.status,
            "acknowledged_at": _iso(self.acknowledged_at),
            "acknowledged_by": self.acknowledged_by,
        }


class HumanAnnotation(Base):
    """Ground truth box drawn / confirmed by a reviewer"""
    __tablename__ = "human_annotations"

    id = Column(Integer, primary_key=True, index=True)
    s3_key = Column(String, index=True)
    species = Column(String)
    bbox = Column(String)  # JSON "[x1, y1, x2, y2]" in pixels
    annotator = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "s3_key": self.s3_key,
            "species": self.species,
            "bbox": _loads(self.bbox),
            "annotator": self.annotator,
            "created_at": _iso(self.created_at),
        }


class EvaluationResult(Base):
    """Online model quality: model predictions vs. human ground truth, per image and species"""
    __tablename__ = "evaluation_results"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    s3_key = Column(String, index=True)
    model_version = Column(String, index=True)
    species = Column(String, index=True)
    true_positives = Column(Integer, default=0)
    false_positives = Column(Integer, default=0)
    false_negatives = Column(Integer, default=0)


class RetrainJob(Base):
    """A retraining request. Created by the console (manual) or the trainer's auto policy;
    executed by the trainer service. Progress lives here so every replica can show it."""
    __tablename__ = "retrain_jobs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    started_at = Column(DateTime)
    finished_at = Column(DateTime)
    status = Column(String, default="queued", index=True)  # queued|running|succeeded|rejected|failed|cancelled
    trigger = Column(String, default="manual")             # manual | auto:annotations | auto:performance
    requested_by = Column(String)
    base_model = Column(String, default="auto")            # auto | <registry version>
    resolved_base_version = Column(String)
    params_json = Column(Text, default="{}")
    auto_promote = Column(Boolean, default=True)
    progress_pct = Column(Float, default=0.0)
    current_epoch = Column(Integer, default=0)
    total_epochs = Column(Integer, default=0)
    status_msg = Column(String, default="Queued")
    logs = Column(Text, default="")
    metrics_json = Column(Text, default="{}")
    baseline_metrics_json = Column(Text, default="{}")
    candidate_version = Column(String)
    promoted = Column(Boolean, default=False)
    mlflow_run_id = Column(String)
    worker = Column(String)
    heartbeat_at = Column(DateTime)
    cancel_requested = Column(Boolean, default=False)

    def to_dict(self):
        return {
            "id": self.id,
            "created_at": _iso(self.created_at),
            "started_at": _iso(self.started_at),
            "heartbeat_at": _iso(self.heartbeat_at),
            "cancel_requested": bool(self.cancel_requested),
            "finished_at": _iso(self.finished_at),
            "status": self.status,
            "trigger": self.trigger,
            "requested_by": self.requested_by,
            "base_model": self.base_model,
            "resolved_base_version": self.resolved_base_version,
            "params": _loads(self.params_json, {}),
            "auto_promote": self.auto_promote,
            "progress_pct": self.progress_pct or 0.0,
            "current_epoch": self.current_epoch or 0,
            "total_epochs": self.total_epochs or 0,
            "status_msg": self.status_msg,
            "logs": (self.logs or "").splitlines()[-200:],
            "metrics": _loads(self.metrics_json, {}),
            "baseline_metrics": _loads(self.baseline_metrics_json, {}),
            "candidate_version": self.candidate_version,
            "promoted": self.promoted,
            "mlflow_run_id": self.mlflow_run_id,
            "is_running": self.status in ("queued", "running"),
        }


def get_new_annotations_count(db):
    """Human labels created since the last finished retraining started (i.e. not yet trained on)"""
    try:
        last = (db.query(RetrainJob)
                .filter(RetrainJob.status.in_(["succeeded", "rejected"]))
                .order_by(RetrainJob.started_at.desc()).first())
        query = db.query(HumanAnnotation)
        if last and last.started_at:
            query = query.filter(HumanAnnotation.created_at > last.started_at)
        return query.count()
    except Exception:
        return 0


def _migrate_schema():
    """Lightweight forward-only migration: rename legacy columns, add columns missing from old tables"""
    inspector = inspect(engine)
    with engine.begin() as conn:
        if inspector.has_table("detection_events"):
            cols = {c["name"] for c in inspector.get_columns("detection_events")}
            # The virtual fence was removed: boundary_crossed became alert_triggered
            if "boundary_crossed" in cols and "alert_triggered" not in cols:
                conn.execute(text("ALTER TABLE detection_events RENAME COLUMN boundary_crossed TO alert_triggered"))
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing = {c["name"] for c in inspect(conn).get_columns(table.name)}
            for column in table.columns:
                if column.name not in existing:
                    col_type = column.type.compile(dialect=engine.dialect)
                    conn.execute(text(f'ALTER TABLE {table.name} ADD COLUMN "{column.name}" {col_type}'))
                    print(f"🧱 Added column {table.name}.{column.name}")


def init_db(retries: int = 15):
    """Create tables (retrying while the database starts up) and apply migrations"""
    is_postgres = engine.dialect.name == "postgresql"
    for attempt in range(1, retries + 1):
        try:
            # Many replicas start at once: serialize DDL with an advisory lock
            with engine.connect() as lock_conn:
                if is_postgres:
                    lock_conn.execute(text("SELECT pg_advisory_lock(7212024)"))
                try:
                    _migrate_schema()
                    Base.metadata.create_all(bind=engine)
                finally:
                    if is_postgres:
                        lock_conn.execute(text("SELECT pg_advisory_unlock(7212024)"))
            print("📋 Database tables initialized successfully.")
            return
        except Exception as e:
            if attempt == retries:
                raise
            print(f"⏳ Database not ready (attempt {attempt}/{retries}): {e}")
            time.sleep(3)


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
