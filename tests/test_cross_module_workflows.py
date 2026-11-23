"""Cross-module integration tests for sales, inventory, suppliers and purchasing."""
from decimal import Decimal

import pytest
from sqlalchemy import create_engine, select, event, func
from sqlalchemy.orm import sessionmaker

from database.base import Base
from models.inventory import Inventory, InventoryMovement
from models.product import Product
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.sales import Sale, SaleItem
from models.supplier import Supplier
from services.purchase_order_service import (
    create_purchase_order,
    place_purchase_order,
    receive_purchase_order_items,
)
from services.sales_service import (
    SalesStockError,
    create_sale,
)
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
            name="Cross Module Test Organization",
            slug="cross-module-test",
            email="cross-module-test@example.test",
            phone="0000000000",
        )
        db.add(test_org)
        db.commit()
        db.refresh(test_org)

        bind_session_to_organization(db, test_org.id)

        yield db

    engine.dispose()


def make_product(session, *, stock="10.000"):
    product = Product(
        name="Integration Product",
        sku="INT-WORKFLOW-001",
        cost_price=Decimal("4.00"),
        selling_price=Decimal("8.00"),
        min_stock=1,
        max_stock=100,
    )
    session.add(product)
    session.flush()
    session.add(Inventory(product_id=product.id, quantity=Decimal(stock)))
    session.add(InventoryMovement(
        product_id=product.id,
        quantity_delta=Decimal(stock),
        balance_after=Decimal(stock),
        movement_type="RECEIPT",
        reason="Opening stock for integration test",
    ))
    session.commit()
    return product


def test_sale_updates_sales_inventory_and_movement_atomically(session):
    product = make_product(session, stock="10.000")

    sale = create_sale(
        session,
        items=[{"product_id": product.id, "quantity": "3"}],
        customer_name="Integration Customer",
    )

    inventory = session.get(Inventory, product.id)
    sale_item = session.scalar(select(SaleItem).where(SaleItem.sale_id == sale.id))
    movement = session.scalar(
        select(InventoryMovement)
        .where(InventoryMovement.reference_id == sale.invoice_number)
    )

    assert sale.status == "COMPLETED"
    assert sale.total_amount == Decimal("24.00")
    assert sale_item.quantity == Decimal("3.000")
    assert inventory.quantity == Decimal("7.000")
    assert movement.movement_type == "SALE"
    assert movement.quantity_delta == Decimal("-3.000")
    assert movement.balance_after == Decimal("7.000")


def test_insufficient_stock_sale_leaves_no_partial_records(session):
    product = make_product(session, stock="2.000")
    product_id = product.id
    sale_count_before = session.scalar(select(func.count()).select_from(Sale))
    movement_count_before = session.scalar(select(func.count()).select_from(InventoryMovement))
    # Service contract: transaction-owning operations receive a fresh session.
    session.rollback()

    with pytest.raises(SalesStockError, match="Insufficient stock"):
        create_sale(session, items=[{"product_id": product_id, "quantity": "3"}])

    session.rollback()
    assert session.get(Inventory, product_id).quantity == Decimal("2.000")
    assert session.scalar(select(func.count()).select_from(Sale)) == sale_count_before
    assert session.scalar(select(func.count()).select_from(InventoryMovement)) == movement_count_before
    assert session.scalar(select(func.count()).select_from(SaleItem)) == 0


def test_purchase_order_receipt_updates_stock_and_ledger(session):
    product = make_product(session, stock="2.000")
    supplier = Supplier(name="Workflow Supplier", is_active=True)
    session.add(supplier)
    session.commit()

    product_id = product.id
    supplier_id = supplier.id
    order = create_purchase_order(
        session,
        supplier_id=supplier_id,
        items=[{
            "product_id": product_id,
            "quantity": "5",
            "unit_cost": "4.00",
        }],
        notes="Cross-module integration test",
    )
    assert order.status == "DRAFT"
    assert session.get(Inventory, product_id).quantity == Decimal("2.000")
    order_id = order.id
    session.rollback()

    order = place_purchase_order(session, order_id)
    assert order.status == "ORDERED"
    order_id = order.id
    session.rollback()

    order_item = session.scalar(
        select(PurchaseOrderItem).where(PurchaseOrderItem.purchase_order_id == order_id)
    )
    item_id = order_item.id
    session.rollback()
    order = receive_purchase_order_items(
        session,
        order_id,
        [{"item_id": item_id, "quantity": "3"}],
    )

    assert order.status == "PARTIALLY_RECEIVED"
    assert session.get(Inventory, product_id).quantity == Decimal("5.000")
    receipt = session.scalar(
        select(InventoryMovement).where(
            InventoryMovement.reference_type == "PURCHASE_ORDER",
            InventoryMovement.reference_id == order.order_number,
        )
    )
    assert receipt.quantity_delta == Decimal("3.000")
    assert receipt.balance_after == Decimal("5.000")
    session.rollback()

    order = receive_purchase_order_items(
        session,
        order_id,
        [{"item_id": item_id, "quantity": "2"}],
    )
    assert order.status == "RECEIVED"
    assert session.get(Inventory, product_id).quantity == Decimal("7.000")
    assert session.scalar(
        select(func.count()).select_from(InventoryMovement).where(
            InventoryMovement.reference_id == order.order_number
        )
    ) == 2
def test_sale_database_failure_rolls_back_all_changes(session, monkeypatch):
    from sqlalchemy.exc import IntegrityError

    from services import sales_service

    product = make_product(session, stock="10.000")
    product_id = product.id

    session.commit()

    stock_before = session.get(Inventory, product_id).quantity
    sales_before = session.scalar(select(func.count()).select_from(Sale))
    items_before = session.scalar(select(func.count()).select_from(SaleItem))
    movements_before = session.scalar(
        select(func.count()).select_from(InventoryMovement)
    )

    # Finish the transaction started by the verification queries.
    session.rollback()

    original_flush = session.flush
    flush_calls = 0

    def fail_second_flush(*args, **kwargs):
        nonlocal flush_calls
        flush_calls += 1

        # First flush saves the Sale; second flush fails after inventory
        # and movement changes have been staged.
        if flush_calls == 2:
            raise IntegrityError(
                "simulated database failure",
                {},
                Exception("simulated constraint failure"),
            )

        return original_flush(*args, **kwargs)

    monkeypatch.setattr(session, "flush", fail_second_flush)

    with pytest.raises(sales_service.SalesError):
        create_sale(
            session,
            items=[{"product_id": product_id, "quantity": "2"}],
        )

    monkeypatch.undo()
    session.rollback()

    assert session.get(Inventory, product_id).quantity == stock_before
    assert session.scalar(select(func.count()).select_from(Sale)) == sales_before
    assert session.scalar(select(func.count()).select_from(SaleItem)) == items_before
    assert (
        session.scalar(select(func.count()).select_from(InventoryMovement))
        == movements_before
    )
def test_purchase_receipt_database_failure_rolls_back_all_changes(
    session, monkeypatch
):
    from sqlalchemy.exc import IntegrityError

    from services import purchase_order_service

    product = make_product(session, stock="10.000")
    supplier = Supplier(name="Rollback Test Supplier", is_active=True)
    session.add(supplier)
    session.commit()

    product_id = product.id
    supplier_id = supplier.id

    # Create and place the purchase order.
    order = create_purchase_order(
        session,
        supplier_id=supplier_id,
        items=[
            {
                "product_id": product_id,
                "quantity": "5",
                "unit_cost": "4.00",
            }
        ],
    )
    order_id = order.id
    session.rollback()

    order = place_purchase_order(session, order_id)
    session.rollback()

    order_item = session.scalar(
        select(PurchaseOrderItem).where(
            PurchaseOrderItem.purchase_order_id == order_id
        )
    )
    item_id = order_item.id
    session.rollback()

    # Capture the state before receiving stock.
    stock_before = session.get(Inventory, product_id).quantity
    received_before = session.get(PurchaseOrderItem, item_id).received_quantity
    order_status_before = session.get(PurchaseOrder, order_id).status

    movements_before = session.scalar(
        select(func.count()).select_from(InventoryMovement)
    )

    session.rollback()

    # Fail the flush that persists receipt changes.
    original_flush = session.flush

    def fail_flush(*args, **kwargs):
        raise IntegrityError(
            "simulated database failure",
            {},
            Exception("simulated constraint failure"),
        )

    monkeypatch.setattr(session, "flush", fail_flush)

    with pytest.raises(IntegrityError, match="simulated database failure"):
        receive_purchase_order_items(
            session,
            order_id,
            [{"item_id": item_id, "quantity": "2"}],
        )

    monkeypatch.undo()
    session.rollback()

    # Verify the transaction left no partial changes.
    assert session.get(Inventory, product_id).quantity == stock_before
    assert (
        session.get(PurchaseOrderItem, item_id).received_quantity
        == received_before
    )
    assert session.get(PurchaseOrder, order_id).status == order_status_before
    assert (
        session.scalar(select(func.count()).select_from(InventoryMovement))
        == movements_before
    )