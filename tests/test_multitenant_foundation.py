from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
import pytest
import models
models.register_models()
from database.base import Base
from models.organization import Organization
from models.user import User
from models.product import Product
from services.tenant_scope import bind_session_to_organization, TenantAccessError, scoped_statement


@pytest.fixture
def db_engine():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    try:
        yield engine
    finally:
        engine.dispose()


def test_tenant_scoped_statement_isolates_organizations(db_engine):

    with Session(db_engine) as session:
        a = Organization(name="A", slug="a", email="a@example.test", phone="")
        b = Organization(name="B", slug="b", email="b@example.test", phone="")
        session.add_all([a, b]); session.flush()
        session.add_all([
            Product(organization_id=a.id, name="A item", sku="SKU-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10),
            Product(organization_id=b.id, name="B item", sku="SKU-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10),
        ])
        session.commit()
        products = list(session.scalars(scoped_statement(Product, a.id)))
        assert [p.name for p in products] == ["A item"]


def test_tenant_bound_session_automatically_filters_orm_selects(db_engine):
    with Session(db_engine) as session:
        a = Organization(name="A", slug="a", email="a@example.test", phone="")
        b = Organization(name="B", slug="b", email="b@example.test", phone="")
        session.add_all([a, b]); session.flush()
        session.add_all([
            Product(organization_id=a.id, name="A item", sku="SKU-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10),
            Product(organization_id=b.id, name="B item", sku="SKU-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10),
        ])
        session.commit()
        bind_session_to_organization(session, a.id)
        assert [p.name for p in session.scalars(select(Product)).all()] == ["A item"]


def test_invalid_tenant_context_is_rejected(db_engine):
    with Session(db_engine) as session:
        for invalid in (None, 0, -1, True, "1"):
            try:
                bind_session_to_organization(session, invalid)
            except TenantAccessError:
                pass
            else:
                raise AssertionError(f"Expected invalid tenant {invalid!r} to be rejected")


def test_tenant_bound_session_assigns_organization_and_rejects_cross_tenant_insert(db_engine):
    with Session(db_engine) as session:
        a = Organization(name="A", slug="a", email="a@example.test", phone="")
        b = Organization(name="B", slug="b", email="b@example.test", phone="")
        session.add_all([a, b]); session.flush()
        bind_session_to_organization(session, a.id)
        product = Product(name="Tenant A", sku="A-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10)
        session.add(product); session.flush()
        assert product.organization_id == a.id
        other = Product(organization_id=b.id, name="Tenant B", sku="B-1", unit="unit", cost_price=0, selling_price=1, min_stock=0, max_stock=10)
        session.add(other)
        try:
            session.flush()
        except TenantAccessError:
            session.rollback()
        else:
            raise AssertionError("Cross-tenant insert should be rejected")
