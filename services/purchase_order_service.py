from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from models.product import Product
from models.supplier import Supplier
from models.inventory import Inventory, InventoryMovement
from models.purchase_order import PurchaseOrder, PurchaseOrderItem


class PurchaseOrderError(Exception):
    """Base exception for purchase order operations."""


class PurchaseOrderValidationError(PurchaseOrderError):
    """Invalid purchase order data."""


class PurchaseOrderNotFoundError(PurchaseOrderError):
    """Purchase order does not exist."""


class PurchaseOrderStockError(PurchaseOrderError):
    """Stock receiving could not be completed."""


CENT = Decimal("0.01")
QUANTITY_STEP = Decimal("0.001")


def _decimal(value, field_name, positive=False, allow_zero=True):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise PurchaseOrderValidationError(
            f"{field_name} must be a valid number."
        )

    if not result.is_finite():
        raise PurchaseOrderValidationError(
            f"{field_name} must be a finite number."
        )

    if positive and result <= 0:
        raise PurchaseOrderValidationError(
            f"{field_name} must be greater than zero."
        )

    if not allow_zero and result == 0:
        raise PurchaseOrderValidationError(
            f"{field_name} cannot be zero."
        )

    if result < 0:
        raise PurchaseOrderValidationError(
            f"{field_name} cannot be negative."
        )

    return result


def _validate_quantity(value, field_name="Quantity"):
    quantity = _decimal(
        value,
        field_name,
        positive=True,
    )

    if quantity != quantity.quantize(QUANTITY_STEP):
        raise PurchaseOrderValidationError(
            f"{field_name} supports a maximum of three decimal places."
        )

    if quantity >= Decimal("100000000000"):
        raise PurchaseOrderValidationError(
            f"{field_name} exceeds the supported limit."
        )

    return quantity


def create_purchase_order(
    session: Session,
    supplier_id: int,
    items: list[dict],
    notes: str = "",
):
    """
    Create a purchase order in DRAFT status.

    Expected items:
    [
        {"product_id": 1, "quantity": 10, "unit_cost": "25.00"}
    ]

    This function commits its own transaction.
    Use a fresh SessionLocal session.
    """

    if not isinstance(items, list) or not items:
        raise PurchaseOrderValidationError(
            "Add at least one product to the purchase order."
        )

    if not isinstance(notes, str):
        raise PurchaseOrderValidationError(
            "Notes must be text."
        )

    notes = notes.strip()

    if len(notes) > 1000:
        raise PurchaseOrderValidationError(
            "Notes cannot exceed 1000 characters."
        )

    validated_items = []
    seen_product_ids = set()

    for item in items:
        if not isinstance(item, dict):
            raise PurchaseOrderValidationError(
                "Each order item must be a dictionary."
            )

        try:
            product_id = int(item["product_id"])
        except (KeyError, ValueError, TypeError):
            raise PurchaseOrderValidationError(
                "Every item must have a valid product ID."
            )

        if product_id <= 0:
            raise PurchaseOrderValidationError(
                "Product IDs must be positive."
            )

        if product_id in seen_product_ids:
            raise PurchaseOrderValidationError(
                "A product can appear only once in an order."
            )

        seen_product_ids.add(product_id)

        quantity = _validate_quantity(
            item.get("quantity"),
            "Order quantity",
        )

        if "unit_cost" not in item:
            raise PurchaseOrderValidationError(
                "Every item must have a unit cost."
            )

        unit_cost = _decimal(
            item["unit_cost"],
            "Unit cost",
        )

        if unit_cost >= Decimal("1000000000000"):
            raise PurchaseOrderValidationError(
                "Unit cost exceeds the supported limit."
            )

        line_total = (quantity * unit_cost).quantize(
            CENT,
            rounding=ROUND_HALF_UP,
        )

        if line_total >= Decimal("100000000000000"):
            raise PurchaseOrderValidationError(
                "Order line total exceeds the supported limit."
            )

        validated_items.append(
            {
                "product_id": product_id,
                "quantity": quantity,
                "unit_cost": unit_cost,
                "line_total": line_total,
            }
        )

    total_amount = sum(
        (item["line_total"] for item in validated_items),
        Decimal("0.00"),
    )

    if total_amount >= Decimal("100000000000000"):
        raise PurchaseOrderValidationError(
            "Purchase order total exceeds the supported limit."
        )

    order_number = f"PO-{uuid4().hex[:12].upper()}"

    try:
        with session.begin():
            supplier = session.get(Supplier, supplier_id)

            if supplier is None or not supplier.is_active:
                raise PurchaseOrderValidationError(
                    "Select an existing active supplier."
                )

            product_ids = [
                item["product_id"] for item in validated_items
            ]

            products = session.scalars(
                select(Product).where(
                    Product.id.in_(product_ids),
                    Product.is_active.is_(True),
                )
            ).all()

            products_by_id = {
                product.id: product for product in products
            }

            if len(products_by_id) != len(product_ids):
                raise PurchaseOrderValidationError(
                    "One or more products do not exist or are inactive."
                )

            order = PurchaseOrder(
                order_number=order_number,
                supplier_id=supplier_id,
                status="DRAFT",
                total_amount=total_amount,
                notes=notes or None,
            )

            for item in validated_items:
                order.items.append(
                    PurchaseOrderItem(
                        product_id=item["product_id"],
                        quantity=item["quantity"],
                        received_quantity=Decimal("0"),
                        unit_cost=item["unit_cost"],
                        line_total=item["line_total"],
                    )
                )

            session.add(order)
            session.flush()

            order_id = order.id

        return get_purchase_order(session, order_id)

    except PurchaseOrderError:
        raise

    except Exception:
        session.rollback()
        raise


def get_purchase_order(session: Session, order_id: int):
    order = session.scalar(
        select(PurchaseOrder).where(
            PurchaseOrder.id == order_id
        )
    )

    if order is None:
        raise PurchaseOrderNotFoundError(
            f"Purchase order {order_id} was not found."
        )

    return order


def list_purchase_orders(
    session: Session,
    status: str | None = None,
):
    statement = select(PurchaseOrder).order_by(
        PurchaseOrder.created_at.desc(),
        PurchaseOrder.id.desc(),
    )

    if status:
        statement = statement.where(
            PurchaseOrder.status == status
        )

    return list(session.scalars(statement).all())


def place_purchase_order(
    session: Session,
    order_id: int,
):
    """
    Transition a DRAFT order to ORDERED.
    Stock is not changed at this stage.
    """

    try:
        with session.begin():
            order = session.scalar(
                select(PurchaseOrder)
                .where(PurchaseOrder.id == order_id)
                .with_for_update()
            )

            if order is None:
                raise PurchaseOrderNotFoundError(
                    f"Purchase order {order_id} was not found."
                )

            if order.status != "DRAFT":
                raise PurchaseOrderValidationError(
                    "Only draft purchase orders can be placed."
                )

            if not order.items:
                raise PurchaseOrderValidationError(
                    "Cannot place an empty purchase order."
                )

            order.status = "ORDERED"

    except PurchaseOrderError:
        raise

    except Exception:
        session.rollback()
        raise

    return get_purchase_order(session, order_id)


def receive_purchase_order_items(
    session: Session,
    order_id: int,
    received_items: list[dict],
):
    """
    Receive some or all outstanding quantities.

    Expected input:
    [
        {"item_id": 1, "quantity": 5},
        {"item_id": 2, "quantity": 3}
    ]

    Updates the order, inventory and movement history
    within one database transaction.

    This function commits its own transaction.
    Use a fresh SessionLocal session.
    """

    if not isinstance(received_items, list) or not received_items:
        raise PurchaseOrderValidationError(
            "Provide at least one item to receive."
        )

    validated_receipts = []
    seen_item_ids = set()

    for item in received_items:
        if not isinstance(item, dict):
            raise PurchaseOrderValidationError(
                "Each received item must be a dictionary."
            )

        try:
            item_id = int(item["item_id"])
        except (KeyError, ValueError, TypeError):
            raise PurchaseOrderValidationError(
                "Every received item must have a valid item ID."
            )

        if item_id <= 0:
            raise PurchaseOrderValidationError(
                "Item IDs must be positive."
            )

        if item_id in seen_item_ids:
            raise PurchaseOrderValidationError(
                "Each purchase order item can appear only once per receipt."
            )

        seen_item_ids.add(item_id)

        quantity = _validate_quantity(
            item.get("quantity"),
            "Received quantity",
        )

        validated_receipts.append(
            {
                "item_id": item_id,
                "quantity": quantity,
            }
        )

    try:
        with session.begin():
            order = session.scalar(
                select(PurchaseOrder)
                .where(PurchaseOrder.id == order_id)
                .with_for_update()
            )

            if order is None:
                raise PurchaseOrderNotFoundError(
                    f"Purchase order {order_id} was not found."
                )

            if order.status not in ("ORDERED", "PARTIALLY_RECEIVED"):
                raise PurchaseOrderValidationError(
                    "Only ordered or partially received orders can be received."
                )

            order_items = {
                item.id: item for item in order.items
            }

            for receipt in validated_receipts:
                order_item = order_items.get(receipt["item_id"])

                if order_item is None:
                    raise PurchaseOrderValidationError(
                        f"Item {receipt['item_id']} does not belong "
                        "to this purchase order."
                    )

                remaining = (
                    Decimal(str(order_item.quantity))
                    - Decimal(str(order_item.received_quantity))
                )

                if receipt["quantity"] > remaining:
                    raise PurchaseOrderValidationError(
                        f"Received quantity exceeds the outstanding "
                        f"quantity for product ID {order_item.product_id}."
                    )

            # Validate all receipts before changing any stock.
            for receipt in validated_receipts:
                order_item = order_items[receipt["item_id"]]
                product_id = order_item.product_id

                inventory = session.scalar(
                    select(Inventory)
                    .where(Inventory.product_id == product_id)
                    .with_for_update()
                )

                if inventory is None:
                    raise PurchaseOrderStockError(
                        f"Inventory record missing for product ID "
                        f"{product_id}. No stock was received."
                    )

                old_balance = Decimal(str(inventory.quantity))
                received_quantity = receipt["quantity"]
                new_balance = old_balance + received_quantity

                if new_balance >= Decimal("100000000000"):
                    raise PurchaseOrderStockError(
                        f"Stock quantity exceeds the supported limit "
                        f"for product ID {product_id}."
                    )

                inventory.quantity = new_balance
                order_item.received_quantity = (
                    Decimal(str(order_item.received_quantity))
                    + received_quantity
                )

                session.add(
                    InventoryMovement(
                        product_id=product_id,
                        quantity_delta=received_quantity,
                        balance_after=new_balance,
                        movement_type="PURCHASE_RECEIPT",
                        reference_type="PURCHASE_ORDER",
                        reference_id=order.order_number,
                        reason=(
                            f"Received against purchase order "
                            f"{order.order_number}"
                        ),
                    )
                )

            session.flush()

            all_received = all(
                Decimal(str(item.received_quantity))
                == Decimal(str(item.quantity))
                for item in order.items
            )

            any_received = any(
                Decimal(str(item.received_quantity)) > 0
                for item in order.items
            )

            if all_received:
                order.status = "RECEIVED"
            elif any_received:
                order.status = "PARTIALLY_RECEIVED"

    except PurchaseOrderError:
        raise

    except Exception:
        session.rollback()
        raise

    return get_purchase_order(session, order_id)