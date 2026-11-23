from decimal import Decimal, InvalidOperation
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from models.product import Product
from models.inventory import Inventory, InventoryMovement
from models.sales import Sale, SaleItem


class SalesError(Exception):
    """Base exception for sales operations."""


class SalesValidationError(SalesError):
    """Invalid sale details."""


class SalesStockError(SalesError):
    """Insufficient inventory."""


class SalesProductNotFoundError(SalesError):
    """Product does not exist or is inactive."""


def _decimal(value, field_name, *, allow_zero=False):
    try:
        result = Decimal(str(value))
    except (InvalidOperation, TypeError, ValueError):
        raise SalesValidationError(
            f"{field_name} must be a valid number."
        ) from None

    if not result.is_finite():
        raise SalesValidationError(
            f"{field_name} must be finite."
        )

    if result < 0 or (result == 0 and not allow_zero):
        requirement = "non-negative" if allow_zero else "greater than zero"
        raise SalesValidationError(
            f"{field_name} must be {requirement}."
        )

    return result


def create_sale(
    session: Session,
    items: list[dict],
    customer_name: str | None = None,
) -> Sale:
    """
    Create a sale and deduct inventory in one database transaction.

    Each item must contain:
        product_id: int
        quantity: positive number

    Selling prices are read from the database, not trusted from the UI.
    """

    if not items:
        raise SalesValidationError(
            "A sale must contain at least one item."
        )

    normalized_items = []
    seen_product_ids = set()

    for item in items:
        if not isinstance(item, dict):
            raise SalesValidationError(
                "Each sale item must be a dictionary."
            )

        product_id = item.get("product_id")

        if (
            isinstance(product_id, bool)
            or not isinstance(product_id, int)
            or product_id <= 0
        ):
            raise SalesValidationError(
                "Each product ID must be a positive integer."
            )

        if product_id in seen_product_ids:
            raise SalesValidationError(
                "A product can appear only once per sale. "
                "Combine its quantities into one item."
            )

        seen_product_ids.add(product_id)

        quantity = _decimal(item.get("quantity"), "Quantity")

        if quantity.as_tuple().exponent < -3:
            raise SalesValidationError(
                "Quantity cannot have more than three decimal places."
            )

        normalized_items.append(
            {
                "product_id": product_id,
                "quantity": quantity,
            }
        )

    if customer_name is not None:
        if not isinstance(customer_name, str):
            raise SalesValidationError(
                "Customer name must be text."
            )

        customer_name = customer_name.strip() or None

    invoice_number = f"INV-{uuid4().hex[:12].upper()}"

    try:
        with session.begin():
            sale_lines = []
            total_amount = Decimal("0.00")

            for item in normalized_items:
                product = session.scalar(
                    select(Product).where(
                        Product.id == item["product_id"],
                        Product.is_active.is_(True),
                    )
                )

                if product is None:
                    raise SalesProductNotFoundError(
                        f"Active product {item['product_id']} not found."
                    )

                inventory = session.scalar(
                    select(Inventory)
                    .where(
                        Inventory.product_id == product.id
                    )
                )

                if inventory is None:
                    raise SalesStockError(
                        f"Inventory record missing for {product.name}."
                    )

                quantity = item["quantity"]
                current_stock = Decimal(str(inventory.quantity))

                if current_stock < quantity:
                    raise SalesStockError(
                        f"Insufficient stock for {product.name}. "
                        f"Available: {current_stock}; requested: {quantity}."
                    )

                unit_price = Decimal(str(product.selling_price))
                line_total = (quantity * unit_price).quantize(
                    Decimal("0.01")
                )

                total_amount += line_total

                sale_lines.append(
                    {
                        "product": product,
                        "inventory": inventory,
                        "quantity": quantity,
                        "unit_price": unit_price,
                        "line_total": line_total,
                    }
                )

            total_amount = total_amount.quantize(Decimal("0.01"))

            sale = Sale(
                invoice_number=invoice_number,
                customer_name=customer_name,
                total_amount=total_amount,
                status="COMPLETED",
            )

            session.add(sale)
            session.flush()

            for line in sale_lines:
                inventory = line["inventory"]
                product = line["product"]
                quantity = line["quantity"]

                inventory.quantity = (
                    Decimal(str(inventory.quantity)) - quantity
                )

                session.add(
                    SaleItem(
                        sale_id=sale.id,
                        product_id=product.id,
                        quantity=quantity,
                        unit_price=line["unit_price"],
                        line_total=line["line_total"],
                    )
                )

                session.add(
                    InventoryMovement(
                        product_id=product.id,
                        quantity_delta=-quantity,
                        balance_after=inventory.quantity,
                        movement_type="SALE",
                        reference_type="SALE",
                        reference_id=invoice_number,
                        reason=f"Sale {invoice_number}",
                    )
                )

            session.flush()

        return sale

    except IntegrityError as exc:
        session.rollback()
        raise SalesError(
            "The sale could not be saved because of a database constraint."
        ) from exc