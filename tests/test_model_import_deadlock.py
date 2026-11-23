"""Regression tests for safe lazy model imports."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_models_package_import_is_lazy_and_registration_loads_all_tables():
    script = r"""
import sys
import models

# A bare package import must not recursively import every model.
assert "models.user" not in sys.modules, "models.user was eagerly imported"

models.register_models()

from database.base import Base
expected = {
    "products",
    "suppliers",
    "inventory",
    "inventory_movements",
    "sales",
    "sale_items",
    "purchase_orders",
    "purchase_order_items",
    "users",
    "audit_logs",
}
assert expected.issubset(set(Base.metadata.tables)), (
    expected - set(Base.metadata.tables)
)

from models import Product, User
assert Product.__tablename__ == "products"
assert User.__tablename__ == "users"
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, (
        f"Model import regression failed.\nSTDOUT:\n{result.stdout}\n"
        f"STDERR:\n{result.stderr}"
    )
