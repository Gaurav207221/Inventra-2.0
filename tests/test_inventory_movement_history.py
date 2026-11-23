"""Focused tests for inventory movement history retrieval."""

from decimal import Decimal

import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from models.supplier import Supplier
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization
from services.inventory_service import (
    get_stock_movements,
    ProductNotFoundError,
)

@pytest.fixture
def session():
    engine = create_engine("sqlite:///:memory:")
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


def make_product(session, sku="HIST-001"):
    product = Product(
        name="Movement History Test Product",
        sku=sku,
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
            quantity=Decimal("15.000"),
        )
    )

    session.add_all([
        InventoryMovement(
            product_id=product.id,
            quantity_delta=Decimal("10.000"),
            balance_after=Decimal("10.000"),
            movement_type="RECEIPT",
            reason="Opening stock",
        ),
        InventoryMovement(
            product_id=product.id,
            quantity_delta=Decimal("5.000"),
            balance_after=Decimal("15.000"),
            movement_type="RECEIPT",
            reason="Additional stock",
        ),
    ])

    session.commit()
    return product


def test_returns_movements_newest_first(session):
    product = make_product(session)

    movements = get_stock_movements(session, product.id)

    assert len(movements) == 2
    assert movements[0].reason == "Additional stock"
    assert movements[1].reason == "Opening stock"


def test_returns_only_requested_number_of_movements(session):
    product = make_product(session)

    movements = get_stock_movements(session, product.id, limit=1)

    assert len(movements) == 1
    assert movements[0].reason == "Additional stock"


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_rejects_invalid_limits(session, limit):
    product = make_product(session)

    with pytest.raises(ValueError):
        get_stock_movements(session, product.id, limit=limit)


def test_missing_product_raises_error(session):
    with pytest.raises(ProductNotFoundError):
        get_stock_movements(session, 99999)


def test_empty_history_returns_empty_list(session):
    product = Product(
        name="Product Without Movements",
        sku="HIST-EMPTY",
        cost_price=Decimal("2.00"),
        selling_price=Decimal("3.00"),
        min_stock=1,
        max_stock=100,
    )
    session.add(product)
    session.commit()

    assert get_stock_movements(session, product.id) == []