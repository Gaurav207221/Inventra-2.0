# lazy exports for database package (to avoid circular import / init cycle)
# don't import database.base, database.connection or models at import time
# if imported early, model registration can run again before model classes are complete
from __future__ import annotations
from importlib import import_module
from typing import Any

_EXPORTS = {
    "Base": ("database.base", "Base"),
    "DATABASE_PATH": ("database.connection", "DATABASE_PATH"),
    "DATABASE_URL": ("database.connection", "DATABASE_URL"),
    "engine": ("database.connection", "engine"),
    "SessionLocal": ("database.connection", "SessionLocal"),
    "get_db_session": ("database.connection", "get_db_session"),
}

__all__ = ["initialize_database", *_EXPORTS]


def initialize_database(*args: Any, **kwargs: Any) -> dict:
    """Initialize the database without importing model modules at package load."""
    module = import_module("database.init_db")
    return module.initialize_database(*args, **kwargs)


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = target
    value = getattr(import_module(module_name), attribute_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
