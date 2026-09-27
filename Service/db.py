import os
import json
from datetime import datetime
from sqlalchemy import create_engine, text, Column, Integer, String, Float, Boolean, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://postgres:postgres@db:5432/wildlife")

engine = create_engine(DATABASE_URL)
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
    alert_triggered = Column(Boolean, default=False, index=True)  # True for wild animals (target classes)

    def to_dict(self):
        return {
            "id": self.id,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "s3_key": self.s3_key,
            "species": self.species,
            "confidence": self.confidence,
            "bbox": json.loads(self.bbox) if self.bbox else None,
            "alert_triggered": self.alert_triggered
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

def migrate_boundary_column():
    """Rename the old boundary_crossed column (virtual fence was removed) on existing databases"""
    if engine.dialect.name != "postgresql":
        return
    with engine.begin() as conn:
        conn.execute(text("""
            DO $$ BEGIN
                IF EXISTS (SELECT 1 FROM information_schema.columns
                           WHERE table_name = 'detection_events' AND column_name = 'boundary_crossed') THEN
                    ALTER TABLE detection_events RENAME COLUMN boundary_crossed TO alert_triggered;
                END IF;
            END $$;
        """))

def init_db():
    import time
    for i in range(15):
        try:
            Base.metadata.create_all(bind=engine)
            migrate_boundary_column()
            print("📋 PostgreSQL tables initialized successfully.")
            return
        except Exception as e:
            print(f"⚠️ Waiting for database to start... (attempt {i+1}/15): {e}")
            time.sleep(3)
    # Final attempt to propagate the error if it still fails
    Base.metadata.create_all(bind=engine)
    migrate_boundary_column()
    print("📋 PostgreSQL tables initialized successfully.")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
