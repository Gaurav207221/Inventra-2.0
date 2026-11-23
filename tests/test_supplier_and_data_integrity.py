"""Workflow tests for supplier services and read-only data-integrity diagnostics."""
from decimal import Decimal

import pandas as pd
import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.sales import Sale, SaleItem
from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from models.supplier import Supplier
from models.organization import Organization
from services.tenant_scope import bind_session_to_organization
from services.data_integrity_service import run_data_integrity_check
from services.supplier_service import (
    SupplierNotFoundError,
    SupplierValidationError,
    create_supplier,
    deactivate_supplier,
    get_supplier,
    list_suppliers,
    update_supplier,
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


def test_supplier_create_search_update_and_deactivate_workflow(session):
    supplier = create_supplier(
        session,
        name="  North Star Supply ",
        contact_person="Asha",
        email="asha@example.com",
        phone="1234567890",
    )
    assert supplier.id is not None
    assert supplier.name == "North Star Supply"
    assert supplier.is_active is True

    assert [item.id for item in list_suppliers(session, search="north")] == [supplier.id]
    assert [item.id for item in list_suppliers(session, active_only=True)] == [supplier.id]

    updated = update_supplier(
        session,
        supplier.id,
        name="North Star Wholesale",
        email="orders@example.com",
    )
    assert updated.name == "North Star Wholesale"
    assert updated.email == "orders@example.com"

    deactivated = deactivate_supplier(session, supplier.id)
    assert deactivated.is_active is False
    assert list_suppliers(session, active_only=True) == []
    assert get_supplier(session, supplier.id).name == "North Star Wholesale"


def test_supplier_rejects_invalid_email_without_persisting(session):
    with pytest.raises(SupplierValidationError, match="valid email"):
        create_supplier(session, name="Invalid Email Supplier", email="not-an-email")
    assert list_suppliers(session) == []


def test_supplier_rejects_blank_name(session):
    with pytest.raises(SupplierValidationError, match="required"):
        create_supplier(session, name="   ")


def test_missing_supplier_raises_domain_error(session):
    with pytest.raises(SupplierNotFoundError):
        get_supplier(session, 9999)


def test_integrity_check_passes_for_consistent_inventory_ledger(session):
    product = Product(name="Integrity Product", sku="INT-001")
    session.add(product)
    session.flush()
    session.add(Inventory(product_id=product.id, quantity=Decimal("3.000")))
    session.add(InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal("3.000"),
        balance_after=Decimal("3.000"),
        movement_type="RECEIPT",
        reason="test opening stock",
    ))
    session.commit()

    report = run_data_integrity_check(session)

    assert report["ok"] is True
    assert report["summary"]["issue_count"] == 0
    assert report["checks"]["sqlite_integrity"]["passed"] is True
    assert report["checks"]["foreign_keys"]["passed"] is True
    assert report["checks"]["stock_ledger_reconciliation"]["passed"] is True


def test_integrity_check_flags_stock_ledger_mismatch(session):
    product = Product(name="Mismatch Product", sku="INT-002")
    session.add(product)
    session.flush()
    session.add(Inventory(product_id=product.id, quantity=Decimal("4.000")))
    session.add(InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal("3.000"),
        balance_after=Decimal("3.000"),
        movement_type="RECEIPT",
        reason="test movement",
    ))
    session.commit()

    report = run_data_integrity_check(session)

    assert report["ok"] is False
    assert any(issue["code"] == "STOCK_LEDGER_MISMATCH" for issue in report["issues"])
def test_integrity_check_flags_sales_total_mismatch(session):
    product = Product(name="Sales Integrity Product", sku="SALE-INT-001")

    sale = Sale(
        invoice_number="INV-INT-001",
        total_amount=Decimal("100.00"),
    )

    session.add_all([product, sale])
    session.flush()

    session.add(SaleItem(
        sale_id=sale.id,
        product_id=product.id,
        quantity=Decimal("2.000"),
        unit_price=Decimal("20.00"),
        line_total=Decimal("40.00"),
    ))
    session.commit()

    report = run_data_integrity_check(session)

    assert report["checks"]["sales_total_reconciliation"]["passed"] is False
    assert any(
        issue["code"] == "SALES_TOTAL_MISMATCH"
        for issue in report["issues"]
    )
    assert report["ok"] is False

def test_integrity_check_flags_purchase_order_total_mismatch(session):
    supplier = Supplier(name="Integrity Test Supplier")
    product = Product(name="PO Integrity Product", sku="PO-INT-001")

    session.add_all([supplier, product])
    session.flush()

    order = PurchaseOrder(
        order_number="PO-INT-001",
        supplier_id=supplier.id,
        status="DRAFT",
        total_amount=Decimal("200.00"),
    )

    session.add(order)
    session.flush()

    session.add(PurchaseOrderItem(
        purchase_order_id=order.id,
        product_id=product.id,
        quantity=Decimal("2.000"),
        received_quantity=Decimal("0.000"),
        unit_cost=Decimal("25.00"),
        line_total=Decimal("50.00"),
    ))
    session.commit()

    report = run_data_integrity_check(session)

    assert (
        report["checks"]["purchase_order_total_reconciliation"]["passed"]
        is False
    )
    assert any(
        issue["code"] == "PURCHASE_ORDER_TOTAL_MISMATCH"
        for issue in report["issues"]
    )
    assert report["ok"] is False


def test_integrity_check_does_not_modify_inventory(session):
    product = Product(name="Read Only Product", sku="READ-ONLY-001")
    session.add(product)
    session.flush()

    inventory = Inventory(
        product_id=product.id,
        quantity=Decimal("5.000"),
    )
    movement = InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal("5.000"),
        balance_after=Decimal("5.000"),
        movement_type="RECEIPT",
        reason="opening stock",
    )

    session.add_all([inventory, movement])
    session.commit()

    original_quantity = inventory.quantity
    original_movement_count = session.query(
        InventoryMovement
    ).count()

    run_data_integrity_check(session)

    session.expire_all()

    updated_inventory = session.get(Inventory, product.id)
    updated_movement_count = session.query(
        InventoryMovement
    ).count()

    assert updated_inventory.quantity == original_quantity
    assert updated_movement_count == original_movement_count

def test_integrity_summary_counts_match_reported_issues(session):
    product = Product(name="Summary Test Product", sku="SUMMARY-001")
    session.add(product)
    session.flush()

    session.add(Inventory(
        product_id=product.id,
        quantity=Decimal("4.000"),
    ))

    session.add(InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal("3.000"),
        balance_after=Decimal("3.000"),
        movement_type="RECEIPT",
        reason="test mismatch",
    ))

    session.commit()

    report = run_data_integrity_check(session)
    issues = report["issues"]

    assert report["summary"]["issue_count"] == len(issues)

    for severity, count in report["summary"]["severity_counts"].items():
        assert count == sum(
            issue["severity"] == severity
            for issue in issues
        )

def test_integrity_check_flags_inconsistent_movement_history(session):
    product = Product(name="Movement History Product", sku="MOV-HIST-001")
    session.add(product)
    session.flush()

    session.add(Inventory(
        product_id=product.id,
        quantity=Decimal("12.000"),
    ))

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
            balance_after=Decimal("14.000"),
            movement_type="RECEIPT",
            reason="Intentionally inconsistent movement",
        ),
        InventoryMovement(
            product_id=product.id,
            quantity_delta=Decimal("-2.000"),
            balance_after=Decimal("12.000"),
            movement_type="SALE",
            reason="Subsequent sale",
        ),
    ])

    session.commit()

    report = run_data_integrity_check(session)

    # Current stock agrees with the latest movement, but an earlier
    # movement records an incorrect running balance.
    assert report["checks"]["stock_ledger_reconciliation"]["passed"] is True

    # The historical inconsistency should be reported.
    assert any(
        issue["code"] == "MOVEMENT_HISTORY_MISMATCH"
        for issue in report["issues"]
    )