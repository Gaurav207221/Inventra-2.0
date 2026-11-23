from datetime import datetime, timedelta

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

import models
models.register_models()
from database.base import Base
from models.inventory import Inventory
from models.product import Product
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.sales import Sale, SaleItem
from models.supplier import Supplier
from services.recommendation_engine_service import build_business_recommendations
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization

@pytest.fixture()
def session():
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)

    with Session(engine) as db:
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


def _sale(db, product, when, quantity, price=10):
    sale = Sale(
        invoice_number=f"INV-{product.id}-{int(when.timestamp())}",
        total_amount=quantity * price,
        status="COMPLETED",
        created_at=when,
    )
    db.add(sale)
    db.flush()
    db.add(SaleItem(
        sale_id=sale.id,
        product_id=product.id,
        quantity=quantity,
        unit_price=price,
        line_total=quantity * price,
    ))


def test_recommendations_include_restock_decline_and_supplier(session):
    now = datetime.now()
    preferred = Supplier(name="Preferred Supply", is_active=True)
    historical = Supplier(name="Historical Supply", is_active=True)
    session.add_all([preferred, historical])
    session.flush()

    p1 = Product(
        name="Declining Critical", sku="P1", category="Grocery",
        cost_price=5, selling_price=10, min_stock=5, max_stock=100,
        preferred_supplier_id=preferred.id, is_active=True,
    )
    p2 = Product(
        name="Growing Product", sku="P2", category="Grocery",
        cost_price=5, selling_price=10, min_stock=5, max_stock=100,
        is_active=True,
    )
    session.add_all([p1, p2])
    session.flush()
    session.add_all([Inventory(product_id=p1.id, quantity=2),
                     Inventory(product_id=p2.id, quantity=30)])

    _sale(session, p1, now - timedelta(days=5), 10)
    _sale(session, p1, now - timedelta(days=35), 20)
    _sale(session, p2, now - timedelta(days=5), 100)
    _sale(session, p2, now - timedelta(days=35), 50)

    po = PurchaseOrder(
        order_number="PO-HIST-1", supplier_id=historical.id,
        status="RECEIVED", total_amount=50,
    )
    session.add(po)
    session.flush()
    session.add(PurchaseOrderItem(
        purchase_order_id=po.id, product_id=p2.id,
        quantity=5, received_quantity=5, unit_cost=5, line_total=25,
    ))
    session.commit()

    phase6 = {
        "recommendations": [{
            "product_id": p1.id,
            "risk_level": "CRITICAL",
            "replenishment_action": "URGENT REORDER REVIEW",
            "review_required": True,
            "suggested_order_quantity": 8,
            "adjusted_suggested_order_quantity": 8,
            "reasons": ["Stockout risk is critical."],
            "predicted_stockout_date": now.date().isoformat(),
        }]
    }
    result = build_business_recommendations(session, phase6, period_days=30)
    rows = result["recommendations"]

    restock = next(r for r in rows if r["type"] == "RESTOCK")
    decline = next(r for r in rows if r["type"] == "DECLINING_SALES")
    performer = next(r for r in rows if r["type"] == "HIGH_PERFORMER")

    assert restock["priority"] == "CRITICAL"
    assert restock["recommended_quantity"] is None
    assert restock["suggested_quantity_for_review"] == 8
    assert restock["supplier"]["supplier_name"] == "Preferred Supply"
    assert decline["product_id"] == p1.id
    assert decline["metrics"]["units_change_pct"] == -50.0
    assert performer["product_id"] == p2.id
    assert performer["supplier"]["supplier_name"] == "Historical Supply"
    assert result["read_only"] is True


def test_no_completed_sales_does_not_create_trend_or_performer(session):
    supplier = Supplier(name="Supplier", is_active=True)
    session.add(supplier)
    session.flush()
    product = Product(
        name="No Sales", sku="ZERO", cost_price=1, selling_price=2,
        min_stock=0, max_stock=10, is_active=True,
    )
    session.add(product)
    session.commit()

    result = build_business_recommendations(session, {"recommendations": []})
    assert result["recommendations"] == []
    assert result["summary"]["declining"] == 0
    assert result["summary"]["high_performing"] == 0


@pytest.mark.parametrize("period", [0, 6, 366, "30"])
def test_invalid_period_is_rejected(session, period):
    with pytest.raises(ValueError):
        build_business_recommendations(
            session, {"recommendations": []}, period_days=period
        )


def test_decline_threshold_validation(session):
    with pytest.raises(ValueError):
        build_business_recommendations(
            session, {"recommendations": []}, decline_threshold_pct=100
        )
