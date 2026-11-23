"""Focused tests for sales-history quality classification."""

from datetime import date, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from models.sales import Sale, SaleItem
from services.sales_history_quality_service import (
    assess_sales_history_quality,
)
from models.supplier import Supplier
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization
from services.sales_history_quality_service import (
    assess_sales_history_quality,
    assess_all_active_products,
    assess_all_active_products_batched,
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

    TestingSession = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )

    with TestingSession() as db:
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


@pytest.fixture
def product(session):
    item = Product(
        name="Quality Test Product",
        sku="QUALITY-001",
        cost_price=Decimal("5.00"),
        selling_price=Decimal("10.00"),
        min_stock=1,
        max_stock=100,
    )
    session.add(item)
    session.flush()

    session.add(
        Inventory(
            product_id=item.id,
            quantity=Decimal("100.000"),
        )
    )
    session.commit()

    return item


END_DATE = datetime(2026, 10, 19).date()


def add_sale(session, product_id, sale_date, quantity=1, status="COMPLETED"):
    """Insert a sale on a fixed date without invoking stock-management logic."""
    sale = Sale(
        invoice_number=f"TEST-{product_id}-{sale_date.isoformat()}",
        total_amount=Decimal("10.00"),
        status=status,
        created_at=datetime.combine(sale_date, datetime.min.time()),
    )
    session.add(sale)
    session.flush()

    session.add(
        SaleItem(
            sale_id=sale.id,
            product_id=product_id,
            quantity=Decimal(str(quantity)),
            unit_price=Decimal("10.00"),
            line_total=Decimal(str(quantity)) * Decimal("10.00"),
        )
    )
    session.commit()

    return sale


def add_sales_on_days(session, product_id, days):
    """Insert one completed sale on each specified day before END_DATE."""
    for offset in days:
        sale_date = END_DATE - timedelta(days=offset)
        add_sale(session, product_id, sale_date)


def test_no_completed_sales_is_insufficient(session, product):
    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=180,
        end_date=END_DATE,
    )

    assert result.quality_level == "INSUFFICIENT"
    assert result.positive_sales_days == 0
    assert result.total_units_sold == 0


def test_four_positive_sales_days_is_low(session, product):
    add_sales_on_days(session, product.id, [1, 3, 5, 7])

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.positive_sales_days == 4
    assert result.quality_level == "LOW"


def test_five_positive_sales_days_can_be_moderate(session, product):
    # Five sales days across 30 calendar days exceed the 10% frequency threshold.
    add_sales_on_days(session, product.id, [1, 5, 10, 15, 20])

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.positive_sales_days == 5
    assert result.quality_level == "MODERATE"


def test_nineteen_positive_sales_days_are_moderate(session, product):
    add_sales_on_days(session, product.id, range(1, 20))

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.positive_sales_days == 19
    assert result.quality_level == "MODERATE"


def test_twenty_positive_sales_days_are_usable(session, product):
    add_sales_on_days(session, product.id, range(1, 21))

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.positive_sales_days == 20
    assert result.quality_level == "USABLE"


def test_intermittent_sales_are_low_quality(session, product):
    # Two sales days in a 30-day window are below the 10% frequency threshold.
    add_sales_on_days(session, product.id, [2, 20])

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.positive_sales_days == 2
    assert result.quality_level == "LOW"


def test_stockout_event_marks_history_low_quality(session, product):
    session.add(
        InventoryMovement(
            product_id=product.id,
            quantity_delta=Decimal("-100.000"),
            balance_after=Decimal("0.000"),
            movement_type="SALE",
            reason="Test stockout event",
            created_at=datetime(2026, 10, 10, 12, 0, 0),
        )
    )
    session.commit()

    add_sales_on_days(session, product.id, range(1, 21))

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.stockout_event_count == 1
    assert result.quality_level == "LOW"


def test_non_completed_sales_are_excluded(session, product):
    add_sale(
        session,
        product.id,
        END_DATE - timedelta(days=1),
        status="CANCELLED",
    )

    result = assess_sales_history_quality(
        session,
        product.id,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result.quality_level == "INSUFFICIENT"
    assert result.positive_sales_days == 0
    assert result.total_units_sold == 0


def test_invalid_lookback_period_is_rejected(session, product):
    with pytest.raises(ValueError, match="lookback_days"):
        assess_sales_history_quality(
            session,
            product.id,
            lookback_days=0,
            end_date=END_DATE,
        )


def test_nonexistent_product_is_rejected(session):
    with pytest.raises(ValueError, match="not found"):
        assess_sales_history_quality(
            session,
            product_id=999999,
            lookback_days=30,
            end_date=END_DATE,
        )


def test_inactive_product_is_rejected(session, product):
    product.is_active = False
    session.commit()

    with pytest.raises(ValueError, match="not found"):
        assess_sales_history_quality(
            session,
            product.id,
            lookback_days=30,
            end_date=END_DATE,
        )

def test_calendar_window_does_not_include_days_before_product_creation(session):
    recent_product = Product(
        name="New Product",
        sku="QUALITY-NEW",
        cost_price=Decimal("1.00"),
        selling_price=Decimal("2.00"),
        min_stock=0,
        max_stock=10,
        created_at=datetime.combine(date.today() - timedelta(days=9), datetime.min.time()),
    )
    session.add(recent_product)
    session.flush()
    result = assess_sales_history_quality(
        session,
        recent_product.id,
        lookback_days=180,
        end_date=date.today(),
    )
    assert result.calendar_days == 10

def test_batched_results_match_individual_assessments(session, product):
    add_sales_on_days(session, product.id, range(1, 21))

    second_product = Product(
        name="Second Quality Product",
        sku="QUALITY-002",
        cost_price=Decimal("3.00"),
        selling_price=Decimal("8.00"),
        min_stock=1,
        max_stock=50,
    )
    session.add(second_product)
    session.flush()

    add_sales_on_days(session, second_product.id, [1, 3, 5, 7])

    expected = assess_all_active_products(
        session,
        lookback_days=30,
        end_date=END_DATE,
    )

    actual = assess_all_active_products_batched(
        session,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert actual == expected


def test_batched_assessment_returns_empty_for_no_active_products(session):
    result = assess_all_active_products_batched(
        session,
        lookback_days=30,
        end_date=END_DATE,
    )

    assert result == []


def test_batched_assessment_rejects_invalid_lookback(session):
    with pytest.raises(ValueError, match="lookback_days"):
        assess_all_active_products_batched(
            session,
            lookback_days=0,
            end_date=END_DATE,
        )

def test_batched_assessment_uses_bounded_database_queries(session, product):
    add_sales_on_days(session, product.id, range(1, 6))

    second_product = Product(
        name="Query Count Product",
        sku="QUALITY-QUERY-002",
        cost_price=Decimal("2.00"),
        selling_price=Decimal("5.00"),
        min_stock=1,
        max_stock=20,
    )
    session.add(second_product)
    session.commit()

    query_count = 0

    def count_queries(conn, cursor, statement, parameters, context, executemany):
        nonlocal query_count
        query_count += 1

    event.listen(session.get_bind(), "before_cursor_execute", count_queries)

    try:
        results = assess_all_active_products_batched(
            session,
            lookback_days=30,
            end_date=END_DATE,
        )
    finally:
        event.remove(
            session.get_bind(),
            "before_cursor_execute",
            count_queries,
        )

    assert len(results) == 2
    assert query_count == 3