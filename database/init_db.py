"""Safe, repeatable initialization of the Inventra database."""
from __future__ import annotations

import logging
from sqlalchemy import inspect
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)


def initialize_database(target_engine: Engine | None = None) -> dict:
    """Register all ORM models, create missing tables, and verify the schema.
    Existing tables and records are not intentionally dropped or replaced.
    """
    # Import these inside the function so package initialization stays lazy.
    from database.base import Base
    from database.connection import DATABASE_PATH, engine

    db_engine = target_engine if target_engine is not None else engine

    try:
        import models
        models.register_models()

        expected_tables = set(Base.metadata.tables.keys())
        if not expected_tables:
            raise RuntimeError(
                "No ORM tables are registered. Check models/__init__.py."
            )

        Base.metadata.create_all(bind=db_engine)
        actual_tables = set(inspect(db_engine).get_table_names())
        missing_tables = sorted(expected_tables - actual_tables)
        if missing_tables:
            raise RuntimeError(
                "Database initialization is incomplete. Missing tables: "
                + ", ".join(missing_tables)
            )

        result = {
            "success": True,
            "database_path": str(DATABASE_PATH) if target_engine is None else None,
            "table_count": len(actual_tables),
            "tables": sorted(actual_tables),
        }
        logger.info("Database initialized successfully; verified %d tables.", len(actual_tables))
        return result
    except Exception as exc:
        logger.exception("Inventra database initialization failed.")
        raise RuntimeError(
            "Database initialization failed. Check application logs for the underlying error."
        ) from exc


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    summary = initialize_database()
    print("Inventra database initialized successfully.")
    print(f"Database location: {summary['database_path']}")
    print(f"Verified tables: {summary['table_count']}")
