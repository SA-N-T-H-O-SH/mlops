"""
Create a PostgreSQL database if it does not exist yet (used before starting MLflow, whose
backend store lives in its own database on the same server / RDS instance).

    python -m Service.ensure_database <database_name>     (server taken from DATABASE_URL)
"""
import sys
import time

from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from Service.config_utils import get_env_with_fallback


def ensure_database(name, retries=20):
    url = make_url(get_env_with_fallback("DATABASE_URL", "postgresql://postgres:postgres@db:5432/wildlife"))
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    for attempt in range(1, retries + 1):
        try:
            with admin.connect() as conn:
                exists = conn.execute(text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": name}).scalar()
                if not exists:
                    conn.execute(text(f'CREATE DATABASE "{name}"'))
                    print(f"🆕 Created database '{name}'")
                else:
                    print(f"✅ Database '{name}' exists")
            return
        except Exception as e:
            if attempt == retries:
                raise
            print(f"⏳ Waiting for PostgreSQL ({attempt}/{retries}): {e}")
            time.sleep(3)


if __name__ == "__main__":
    ensure_database(sys.argv[1] if len(sys.argv) > 1 else "mlflow")
