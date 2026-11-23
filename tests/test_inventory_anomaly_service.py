from datetime import datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from models.supplier import Supplier
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization
from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from services.inventory_anomaly_service import detect_inventory_anomalies
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization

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


def add_product(session, sku="ANOM-001"):
    product = Product(name="Anomaly Test Product", sku=sku)
    session.add(product)
    session.flush()

    session.add(
        Inventory(
            product_id=product.id,
            quantity=Decimal("10.000"),
        )
    )
    session.flush()

    return product


def add_movement(
    session,
    product_id,
    quantity_delta,
    movement_type="RECEIPT",
    reason="Test movement",
    created_at=None,
):
    movement = InventoryMovement(
        product_id=product_id,
        quantity_delta=Decimal(str(quantity_delta)),
        balance_after=Decimal("10.000"),
        movement_type=movement_type,
        reason=reason,
    )

    if created_at is not None:
        movement.created_at = created_at

    session.add(movement)
    session.flush()

    return movement


def test_empty_database_returns_no_anomalies(session):
    report = detect_inventory_anomalies(session)

    assert report["ok"] is True
    assert report["anomaly_count"] == 0
    assert report["anomalies"] == []
    assert report["read_only"] is True


def test_large_movement_with_insufficient_history_is_flagged(session):
    product = add_product(session)

    add_movement(session, product.id, "2")
    add_movement(session, product.id, "3")
    add_movement(session, product.id, "25")

    session.commit()

    report = detect_inventory_anomalies(session, product_id=product.id)

    assert any(
        item["code"] == "LARGE_MOVEMENT_LOW_HISTORY"
        for item in report["anomalies"]
    )


def test_large_movement_after_sufficient_history_is_flagged(session):
    product = add_product(session)

    for quantity in ["1", "2", "2", "3", "2"]:
        add_movement(session, product.id, quantity)

    add_movement(session, product.id, "30")

    session.commit()

    report = detect_inventory_anomalies(session, product_id=product.id)

    assert any(
        item["code"] == "UNUSUALLY_LARGE_MOVEMENT"
        for item in report["anomalies"]
    )


def test_adjustment_without_reason_is_flagged(session):
    product = add_product(session)

    add_movement(
        session,
        product.id,
        "2",
        movement_type="ADJUSTMENT",
        reason="   ",
    )

    session.commit()

    report = detect_inventory_anomalies(session, product_id=product.id)

    assert any(
        item["code"] == "ADJUSTMENT_MISSING_REASON"
        for item in report["anomalies"]
    )


def test_rapid_repeated_movements_are_flagged(session):
    product = add_product(session)
    start = datetime(2026, 1, 1, 10, 0, 0)

    for index in range(5):
        add_movement(
            session,
            product.id,
            "1",
            created_at=start + timedelta(minutes=index),
        )

    session.commit()

    report = detect_inventory_anomalies(session, product_id=product.id)

    assert any(
        item["code"] == "RAPID_REPEATED_MOVEMENTS"
        for item in report["anomalies"]
    )


def test_product_filter_excludes_other_products(session):
    first = add_product(session, "ANOM-001")
    second = add_product(session, "ANOM-002")

    add_movement(session, first.id, "2")
    add_movement(session, second.id, "3")

    session.commit()

    report = detect_inventory_anomalies(session, product_id=first.id)

    assert report["products_checked"] == 1
    assert all(
        item["product_id"] == first.id
        for item in report["anomalies"]
    )


@pytest.mark.parametrize("limit", [0, -1, 20001])
def test_invalid_limits_are_rejected(session, limit):
    with pytest.raises(ValueError, match="Limit"):
        detect_inventory_anomalies(session, limit=limit)


def test_invalid_product_id_is_rejected(session):
    with pytest.raises(ValueError, match="Product ID"):
        detect_inventory_anomalies(session, product_id=0)

def test_detection_does_not_modify_inventory_or_movements(session):
    product = add_product(session)

    add_movement(
        session,
        product.id,
        "5",
        movement_type="RECEIPT",
        reason="Initial test stock",
    )

    session.commit()

    inventory_before = session.get(Inventory, product.id).quantity
    movements_before = session.query(InventoryMovement).count()

    report = detect_inventory_anomalies(
        session,
        product_id=product.id,
    )

    inventory_after = session.get(Inventory, product.id).quantity
    movements_after = session.query(InventoryMovement).count()

    assert report["read_only"] is True
    assert inventory_after == inventory_before
    assert movements_after == movements_before