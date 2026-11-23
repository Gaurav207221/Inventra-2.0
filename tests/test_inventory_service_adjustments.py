"""Regression tests for manual inventory adjustments and ledger consistency."""
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, select, func, event
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from services.inventory_service import (
    adjust_stock,
    get_stock,
    InventoryError,
    ProductNotFoundError,
)
from models.supplier import Supplier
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

    testing_session = sessionmaker(
        bind=engine, autoflush=False, expire_on_commit=False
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


def make_product(session, stock="10.000"):
    product = Product(
        name="Adjustment Product",
        sku="ADJ-001",
        cost_price=Decimal("2.00"),
        selling_price=Decimal("3.00"),
        min_stock=1,
        max_stock=100,
    )
    session.add(product)
    session.flush()
    session.add(Inventory(product_id=product.id, quantity=Decimal(stock)))
    session.add(InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal(stock) if Decimal(stock) else Decimal("1.000"),
        balance_after=Decimal(stock),
        movement_type="OPENING_BALANCE",
        reason="Test opening balance",
    ))
    session.commit()
    return product


def test_adjust_stock_increase_updates_balance_and_ledger(session):
    product = make_product(session, "10.000")

    balance = adjust_stock(session, product.id, "14.250", "Physical count")

    assert balance == Decimal("14.250")
    assert get_stock(session, product.id) == Decimal("14.250")
    movement = session.scalar(
        select(InventoryMovement)
        .where(InventoryMovement.product_id == product.id)
        .order_by(InventoryMovement.id.desc())
    )
    assert movement.movement_type == "ADJUSTMENT"
    assert movement.quantity_delta == Decimal("4.250")
    assert movement.balance_after == Decimal("14.250")
    assert movement.reason == "Physical count"


def test_adjust_stock_decrease_updates_balance_and_ledger(session):
    product = make_product(session, "10.000")

    balance = adjust_stock(session, product.id, "3.500")

    assert balance == Decimal("3.500")
    movement = session.scalar(
        select(InventoryMovement)
        .where(InventoryMovement.product_id == product.id)
        .order_by(InventoryMovement.id.desc())
    )
    assert movement.quantity_delta == Decimal("-6.500")
    assert movement.balance_after == Decimal("3.500")


def test_adjust_stock_to_same_balance_does_not_create_movement(session):
    product = make_product(session, "10.000")
    before = session.scalar(
        select(func.count()).select_from(InventoryMovement)
    )
    product_id = product.id
    session.rollback()  # Stock-adjustment service owns its transaction.

    assert adjust_stock(session, product_id, "10.000") == Decimal("10.000")
    after = session.scalar(select(func.count()).select_from(InventoryMovement))
    assert after == before


@pytest.mark.parametrize("value", ["-1", "NaN", "Infinity", "1.0001", "not-a-number"])
def test_adjust_stock_rejects_invalid_target_without_changes(session, value):
    product = make_product(session, "10.000")
    before = session.scalar(select(func.count()).select_from(InventoryMovement))

    with pytest.raises(InventoryError):
        adjust_stock(session, product.id, value)

    assert get_stock(session, product.id) == Decimal("10.000")
    after = session.scalar(select(func.count()).select_from(InventoryMovement))
    assert after == before


def test_adjust_stock_missing_product_fails(session):
    session.rollback()

    with pytest.raises(ProductNotFoundError):
        adjust_stock(session, 99999, "4")
