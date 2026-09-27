import os
import json
from datetime import datetime
from sqlalchemy import create_engine, Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

from Service.config_utils import get_env_with_fallback

raw_db_url = os.getenv("DATABASE_URL")
if not raw_db_url:
    import socket
    try:
        socket.gethostbyname("db")
        default_url = "postgresql://postgres:postgres@db:5432/wildlife"
    except socket.gaierror:
        default_url = "postgresql://postgres:postgres@127.0.0.1:5432/wildlife"
        print("[FALLBACK] Host 'db' not resolvable. Using localhost database fallback: 'postgresql://postgres:postgres@127.0.0.1:5432/wildlife'")
    DATABASE_URL = get_env_with_fallback("DATABASE_URL", default_url)
else:
    DATABASE_URL = get_env_with_fallback("DATABASE_URL")

try:
    engine = create_engine(DATABASE_URL)
except Exception:
    sqlite_url = "sqlite:///./wildlife.db"
    print(f"[FALLBACK] PostgreSQL engine creation failed. Using local SQLite fallback: '{sqlite_url}'")
    engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class DetectionEvent(Base):
    __tablename__ = "detection_events"

    id = Column(Integer, primary_key=True, index=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    s3_key = Column(String, index=True)
    species = Column(String, index=True)
    confidence = Column(Float)
    bbox = Column(String)  # Stored as serialized JSON string (e.g., "[x1, y1, x2, y2]")
    boundary_crossed = Column(Boolean, default=False, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "s3_key": self.s3_key,
            "species": self.species,
            "confidence": self.confidence,
            "bbox": json.loads(self.bbox) if self.bbox else None,
            "boundary_crossed": self.boundary_crossed
        }

class HumanAnnotation(Base):
    __tablename__ = "human_annotations"

    id = Column(Integer, primary_key=True, index=True)
    s3_key = Column(String, index=True)
    species = Column(String)
    bbox = Column(String)  # Stored as serialized JSON string (e.g., "[x_center, y_center, width, height]")
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id": self.id,
            "s3_key": self.s3_key,
            "species": self.species,
            "bbox": json.loads(self.bbox) if self.bbox else None,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }

class RetrainLog(Base):
    __tablename__ = "retrain_logs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)
    epochs = Column(Integer, default=10)
    batch_size = Column(Integer, default=8)
    optimizer = Column(String, default="AdamW")
    metrics_json = Column(String, default="{}")

def get_new_annotations_count(db):
    try:
        last_retrain = db.query(RetrainLog).order_by(RetrainLog.created_at.desc()).first()
        if last_retrain and last_retrain.created_at:
            return db.query(HumanAnnotation).filter(HumanAnnotation.created_at > last_retrain.created_at).count()
        return db.query(HumanAnnotation).count()
    except Exception:
        return 0

def init_db():
    import time
    from sqlalchemy import text
    try:
        Base.metadata.create_all(bind=engine)
        with engine.connect() as conn:
            try:
                if engine.name == "sqlite":
                    res = conn.execute(text("PRAGMA table_info(detection_events);")).fetchall()
                    cols = [r[1] for r in res]
                    if "track_id" not in cols:
                        conn.execute(text("ALTER TABLE detection_events ADD COLUMN track_id INTEGER;"))
                        conn.commit()
                else:
                    conn.execute(text("ALTER TABLE detection_events ADD COLUMN IF NOT EXISTS track_id INTEGER;"))
                    conn.commit()
            except Exception as mig_err:
                print(f"⚠️ Column check note: {mig_err}")
        print("📋 Database tables initialized successfully.")
    except Exception as e:
        print(f"⚠️ Database initialization notice: {e}")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
