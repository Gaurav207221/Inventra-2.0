import os
from pathlib import Path

from sqlalchemy import URL, create_engine, event
from sqlalchemy.orm import sessionmaker

from database.base import Base



# PROJECT CONFIGURATION
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_FILE = os.getenv("INVENTRA_DB_FILE", "inventra.db")
DATABASE_PATH = DATA_DIR / DATABASE_FILE

DATABASE_URL = URL.create(
    drivername="sqlite",
    database=str(DATABASE_PATH),
)



# DATABASE ENGINE
engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False,
        "timeout": 30,
    },
    pool_pre_ping=True,
)



# SQLITE CONNECTION SETTINGS
@event.listens_for(engine, "connect")
def configure_sqlite_connection(dbapi_connection, connection_record):
    """Configure integrity and lock-wait settings."""

    cursor = dbapi_connection.cursor()

    try:
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute("PRAGMA busy_timeout = 30000")
    finally:
        cursor.close()



# SESSION MANAGEMENT
SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    expire_on_commit=False,
)


def get_db_session():
    """
    Provide a database session.

    Commits are controlled by the service layer.
    Failed operations are rolled back automatically.
    """

    session = SessionLocal()

    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


__all__ = [
    "Base",
    "DATABASE_PATH",
    "DATABASE_URL",
    "engine",
    "SessionLocal",
    "get_db_session",
]