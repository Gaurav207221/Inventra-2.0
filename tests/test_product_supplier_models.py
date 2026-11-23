from decimal import Decimal

import pytest
from sqlalchemy import create_engine, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models import Product, Supplier, Inventory
from models import Organization
from services.tenant_scope import bind_session_to_organization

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

def test_tables_exist(session):
    inspector = inspect(session.get_bind())

    assert inspector.has_table("products")
    assert inspector.has_table("suppliers")


def test_create_supplier_and_product(session):
    supplier = Supplier(
        name="ABC Suppliers",
        email="supplier@example.com",
    )

    session.add(supplier)
    session.flush()

    product = Product(
        name="Cola 2L",
        sku="COLA-2L",
        barcode="8901234500059",
        cost_price=Decimal("60.00"),
        selling_price=Decimal("90.00"),
        min_stock=10,
        max_stock=100,
        preferred_supplier=supplier,
    )

    session.add(product)
    session.commit()

    assert product.id is not None
    assert product.preferred_supplier.name == "ABC Suppliers"


def test_duplicate_sku_is_rejected(session):
    session.add(
        Product(
            name="Product One",
            sku="SKU-001",
        )
    )
    session.commit()

    session.add(
        Product(
            name="Product Two",
            sku="SKU-001",
        )
    )

    with pytest.raises(IntegrityError):
        session.commit()

    session.rollback()


def test_negative_cost_is_rejected(session):
    session.add(
        Product(
            name="Invalid Product",
            sku="INVALID-001",
            cost_price=Decimal("-10.00"),
        )
    )

    with pytest.raises(IntegrityError):
        session.commit()

    session.rollback()