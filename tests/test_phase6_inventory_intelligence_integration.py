from datetime import date, datetime, timedelta
from decimal import Decimal

import pandas as pd
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.product import Product
from models.sales import Sale, SaleItem
import services.inventory_intelligence_service as intelligence_service
from services.inventory_replenishment_safeguards import get_inventory_intelligence_with_incoming
from models.supplier import Supplier
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization
from services.forecasting_service import (
    get_daily_sales,
    get_daily_sales_for_products,
)
@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, record):
        cursor = connection.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.close()

    Base.metadata.create_all(engine)

    testing_session = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with testing_session() as db:
        test_org = Organization(
            name="Test Organization",
            slug="test-organization",
            email="test-organization@example.test",
            phone="0000000000",
        )
        db.add(test_org)
        db.commit()
        db.refresh(test_org)

        bind_session_to_organization(db, test_org.id)

        yield db

    engine.dispose()


def create_product(session, *, sku="PHASE6-001", stock=12, maximum=100):
    product = Product(
        name="Phase 6 Test Product",
        sku=sku,
        cost_price=Decimal("5.00"),
        selling_price=Decimal("10.00"),
        min_stock=2,
        max_stock=maximum,
        created_at=datetime.combine(date.today() - timedelta(days=120), datetime.min.time()),
    )
    session.add(product)
    session.flush()
    session.add(Inventory(product_id=product.id, quantity=Decimal(str(stock))))
    session.flush()
    return product


def add_sale(session, product_id, sale_date, quantity=2):
    sale = Sale(
        invoice_number=f"P6-{product_id}-{sale_date.isoformat()}",
        total_amount=Decimal(str(quantity * 10)),
        status="COMPLETED",
        created_at=datetime.combine(sale_date, datetime.min.time()),
    )
    session.add(sale)
    session.flush()
    session.add(SaleItem(
        sale_id=sale.id,
        product_id=product_id,
        quantity=Decimal(str(quantity)),
        unit_price=Decimal("10.00"),
        line_total=Decimal(str(quantity * 10)),
    ))


def test_usable_history_integrates_velocity_safety_stock_and_stockout_date(session, monkeypatch):
    product = create_product(session, stock=12)
    today = date.today()
    for offset in range(0, 90, 3):
        add_sale(session, product.id, today - timedelta(days=offset), quantity=2)
    session.commit()

    def fake_forecast(sales, horizon):
        return {
            "forecast": pd.DataFrame({
                "date": pd.date_range(today + timedelta(days=1), periods=horizon, freq="D"),
                "predicted_demand": [2.0] * horizon,
            }),
            "model_name": "Test Baseline",
            "quality_status": "Good",
            "status": "baseline",
        }

    monkeypatch.setattr(intelligence_service, "forecast_demand", fake_forecast)
    from concurrent.futures import Future
    class ImmediateExecutor:
        def __init__(self, max_workers):
            self.max_workers = max_workers

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def submit(self, fn, *args, **kwargs):
            future = Future()
            try:
                future.set_result(fn(*args, **kwargs))
            except Exception as exc:
                future.set_exception(exc)
            return future
    monkeypatch.setattr(
        intelligence_service,
        "ProcessPoolExecutor",
        ImmediateExecutor,
    )
    stock_before = session.get(Inventory, product.id).quantity
    sales_count_before = session.query(Sale).count()
    movements_before = session.query(InventoryMovement).count()
    result = get_inventory_intelligence_with_incoming(
        session,
        horizon_days=7,
        lookback_days=90,
        lead_time_days=5,
        safety_stock_days=3,
        service_level=0.95,
    )

    row = next(item for item in result["recommendations"] if item["product_id"] == product.id)
    assert row["history_quality"] == "USABLE"
    assert row["sales_velocity_units_per_day"] == pytest.approx(60 / 90, abs=0.001)
    assert row["safety_stock_method"] == "STATISTICAL"
    assert row["safety_stock_quantity"] > 0
    assert row["reorder_point"] == pytest.approx(10 + row["safety_stock_quantity"], abs=0.01)
    assert row["estimated_days_until_stockout"] == 6.0
    assert row["predicted_stockout_date"] == (today + timedelta(days=6)).isoformat()
    assert row["seasonality"]["weekly_status"] == "AVAILABLE"
    assert result["read_only"] is True
    assert result["purchase_order_validation_issue_count"] == 0
    assert row["incoming_purchase_order_quantity"] == 0
    assert session.get(Inventory, product.id).quantity == stock_before
    assert session.query(Sale).count() == sales_count_before
    assert session.query(InventoryMovement).count() == movements_before


def test_no_recorded_sales_with_stock_is_dead_stock_candidate_not_auto_order(session, monkeypatch):
    product = create_product(session, sku="PHASE6-002", stock=20)
    # A sale 120 days ago is outside the 90-day dead-stock window.
    add_sale(session, product.id, date.today() - timedelta(days=120), quantity=1)
    session.commit()

    result = intelligence_service.get_inventory_intelligence(
        session,
        horizon_days=7,
        lookback_days=180,
        lead_time_days=5,
        safety_stock_days=3,
        dead_stock_days=90,
    )
    row = next(item for item in result["recommendations"] if item["product_id"] == product.id)

    assert row["history_quality"] == "LOW"
    assert row["inventory_classification"] == "DEAD_STOCK_CANDIDATE"
    assert row["is_dead_stock_candidate"] is True
    assert row["classification_review_required"] is True
    assert row["review_required"] is True
    assert row["reorder_point"] == 0
    assert row["suggested_order_quantity"] == 0

def test_low_quality_history_skips_forecasting(session, monkeypatch):
    product = create_product(
        session,
        sku="PHASE6-LOW",
        stock=20,
    )

    # Only two positive-sales days in the observation window.
    today = date.today()
    add_sale(session, product.id, today - timedelta(days=5))
    add_sale(session, product.id, today - timedelta(days=15))
    session.commit()

    def unexpected_forecast(*args, **kwargs):
        pytest.fail("Forecasting must be skipped for LOW-quality history")

    monkeypatch.setattr(
        intelligence_service,
        "forecast_demand",
        unexpected_forecast,
    )

    result = intelligence_service.get_inventory_intelligence(
        session,
        horizon_days=7,
        lookback_days=90,
    )

    row = next(
        item for item in result["recommendations"]
        if item["product_id"] == product.id
    )

    assert row["history_quality"] == "LOW"
    assert row["forecast_status"] == "LOW CONFIDENCE — MANUAL REVIEW"
    assert row["review_required"] is True
    assert row["forecast_daily_demand"] is None

def test_insufficient_history_skips_forecasting(session, monkeypatch):
    product = create_product(
        session,
        sku="PHASE6-INSUFFICIENT",
        stock=20,
    )
    session.commit()

    def unexpected_forecast(*args, **kwargs):
        pytest.fail("Forecasting must be skipped for INSUFFICIENT history")

    monkeypatch.setattr(
        intelligence_service,
        "forecast_demand",
        unexpected_forecast,
    )

    result = intelligence_service.get_inventory_intelligence(
        session,
        horizon_days=7,
        lookback_days=90,
    )

    row = next(
        item for item in result["recommendations"]
        if item["product_id"] == product.id
    )

    assert row["history_quality"] == "INSUFFICIENT"
    assert row["forecast_status"] == "LOW CONFIDENCE — MANUAL REVIEW"
    assert row["review_required"] is True
    assert row["forecast_daily_demand"] is None

def test_batched_daily_sales_matches_individual_retrieval(session):
    product_a = create_product(session, sku="BATCH-001")
    product_b = create_product(session, sku="BATCH-002")

    today = date.today()
    start_date = today - timedelta(days=30)

    add_sale(session, product_a.id, today - timedelta(days=5), quantity=4)
    add_sale(session, product_a.id, today - timedelta(days=2), quantity=3)

    session.commit()

    start_dates = {
        product_a.id: start_date,
        product_b.id: start_date,
    }

    batched = get_daily_sales_for_products(session, start_dates)

    individual_a = get_daily_sales(
        session, product_a.id, start_date
    )
    individual_b = get_daily_sales(
        session, product_b.id, start_date
    )

    pd.testing.assert_frame_equal(
        batched[product_a.id].reset_index(drop=True),
        individual_a.reset_index(drop=True),
    )

    pd.testing.assert_frame_equal(
        batched[product_b.id].reset_index(drop=True),
        individual_b.reset_index(drop=True),
    )

    assert batched[product_b.id].empty

def test_forecast_product_worker_returns_forecast(monkeypatch):
    import pandas as pd

    from services import inventory_intelligence_service as service

    expected = {
        "status": "success",
        "model_name": "Test Model",
    }

    def fake_forecast_demand(sales, horizon):
        assert isinstance(sales, pd.DataFrame)
        assert horizon == 14
        return expected

    monkeypatch.setattr(
        service,
        "forecast_demand",
        fake_forecast_demand,
    )

    sales = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=30),
        "quantity": [5.0] * 30,
    })

    result = service._forecast_product_worker(sales, 14)

    assert result == expected

def test_parallel_failure_uses_sequential_forecast_fallback(
    session, monkeypatch
):
    product = create_product(session, sku="PHASE6-FALLBACK")
    today = date.today()

    for offset in range(0, 90, 3):
        add_sale(
            session,
            product.id,
            today - timedelta(days=offset),
            quantity=2,
        )

    session.commit()

    class BrokenExecutor:
        def __init__(self, max_workers):
            self.max_workers = max_workers

        def __enter__(self):
            raise RuntimeError("Simulated process startup failure")

        def __exit__(self, *args):
            return False

    worker_calls = []

    def fake_worker(sales, horizon_days):
        worker_calls.append(horizon_days)

        return {
            "status": "baseline",
            "model_name": "Sequential Fallback",
            "quality_status": "Good",
            "forecast": pd.DataFrame({
                "date": pd.date_range(
                    today + timedelta(days=1),
                    periods=horizon_days,
                ),
                "predicted_demand": [2.0] * horizon_days,
            }),
        }

    monkeypatch.setattr(
        intelligence_service,
        "ProcessPoolExecutor",
        BrokenExecutor,
    )

    monkeypatch.setattr(
        intelligence_service,
        "_forecast_product_worker",
        fake_worker,
    )

    demand, quality, errors = intelligence_service.build_forecast_inputs(
        session,
        horizon_days=7,
        lookback_days=90,
    )

    assert worker_calls == [7]
    assert product.id in demand
    assert demand[product.id] == pytest.approx(2.0)
    assert quality[product.id]["forecast_model"] == "Sequential Fallback"
    assert any("Parallel forecasting unavailable" in error for error in errors)