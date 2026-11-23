"""Transaction safety tests for inventory operations."""

from decimal import Decimal

import pytest
from sqlalchemy import create_engine, select, func, event
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from services.inventory_service import (
    remove_stock,
    get_stock,
    InsufficientStockError,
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


def make_product(session, stock="5.000"):
    product = Product(
        name="Transaction Test Product",
        sku="TXN-001",
        cost_price=Decimal("2.00"),
        selling_price=Decimal("3.00"),
        min_stock=1,
        max_stock=100,
    )
    session.add(product)
    session.flush()

    session.add(
        Inventory(
            product_id=product.id,
            quantity=Decimal(stock),
        )
    )
    session.add(
        InventoryMovement(
            product_id=product.id,
            quantity_delta=Decimal(stock),
            balance_after=Decimal(stock),
            movement_type="OPENING_BALANCE",
            reason="Transaction safety test",
        )
    )

    session.commit()
    return product


def test_failed_stock_removal_leaves_no_partial_changes(session):
    product = make_product(session, "5.000")
    product_id = product.id

    movement_count_before = session.scalar(
        select(func.count()).select_from(InventoryMovement)
    )

    # The service owns its transaction; give it a fresh transaction.
    session.rollback()

    with pytest.raises(InsufficientStockError):
        remove_stock(session, product_id, "8.000")

    # Verify persisted state after the failed transaction.
    session.rollback()

    assert get_stock(session, product_id) == Decimal("5.000")

    movement_count_after = session.scalar(
        select(func.count()).select_from(InventoryMovement)
    )
    assert movement_count_after == movement_count_before


def test_session_recovers_after_failed_stock_removal(session):
    product = make_product(session, "5.000")
    product_id = product.id

    session.rollback()

    with pytest.raises(InsufficientStockError):
        remove_stock(session, product_id, "8.000")

    session.rollback()

    # A valid operation should still succeed on the same session.
    assert remove_stock(session, product_id, "2.000") == Decimal("3.000")
    assert get_stock(session, product_id) == Decimal("3.000")