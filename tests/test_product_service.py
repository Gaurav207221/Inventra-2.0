import pytest

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from database.base import Base
from models import Product, Inventory, InventoryMovement, Supplier, Organization
from services.tenant_scope import bind_session_to_organization

from services.product_service import (
    create_product,
    get_product,
    get_product_by_barcode,
    get_product_by_sku,
    list_products,
    update_product,
    deactivate_product,
    DuplicateProductError,
    ProductNotFoundError,
    ProductValidationError,
)


@pytest.fixture
def session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(dbapi_connection, connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)

    TestingSession = sessionmaker(
        bind=engine,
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


def create_sample_product(session, **overrides):
    data = {
        "name": "Cola 2L",
        "sku": "COLA-2L",
        "barcode": "1234567890123",
        "category": "Beverages",
        "unit": "bottle",
        "cost_price": "30.00",
        "selling_price": "45.00",
        "min_stock": 10,
        "max_stock": 100,
    }

    data.update(overrides)

    return create_product(session, **data)


def test_create_product_and_inventory(session):
    product = create_sample_product(session)

    assert product.id is not None
    assert product.name == "Cola 2L"
    assert product.sku == "COLA-2L"
    assert product.inventory.quantity == 0


def test_duplicate_sku_is_rejected(session):
    create_sample_product(session)

    with pytest.raises(DuplicateProductError):
        create_sample_product(
            session,
            name="Another Cola",
            barcode="9876543210123",
        )


def test_duplicate_barcode_is_rejected(session):
    create_sample_product(session)

    with pytest.raises(DuplicateProductError):
        create_sample_product(
            session,
            name="Another Cola",
            sku="COLA-NEW",
        )


def test_lookup_by_sku_and_barcode(session):
    product = create_sample_product(session)

    assert get_product_by_sku(
        session, "COLA-2L"
    ).id == product.id

    assert get_product_by_barcode(
        session, "1234567890123"
    ).id == product.id


def test_search_products(session):
    create_sample_product(session)

    create_sample_product(
        session,
        name="Orange Juice",
        sku="JUICE-1L",
        barcode="2222222222222",
        category="Juices",
    )

    results = list_products(session, search="Orange")

    assert len(results) == 1
    assert results[0].name == "Orange Juice"


def test_update_product(session):
    product = create_sample_product(session)

    updated = update_product(
        session,
        product.id,
        name="Cola 2L Bottle",
        selling_price="50.00",
    )

    assert updated.name == "Cola 2L Bottle"
    assert str(updated.selling_price) == "50.00"


def test_invalid_stock_thresholds(session):
    with pytest.raises(ProductValidationError):
        create_sample_product(
            session,
            min_stock=100,
            max_stock=10,
        )


def test_missing_product(session):
    with pytest.raises(ProductNotFoundError):
        get_product(session, 9999)


def test_deactivate_product(session):
    product = create_sample_product(session)

    deactivate_product(session, product.id)

    active_products = list_products(session)

    assert all(item.id != product.id for item in active_products)
