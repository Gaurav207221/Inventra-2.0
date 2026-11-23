from decimal import Decimal, InvalidOperation
from sqlalchemy import select
from sqlalchemy.orm import Session
from models import Inventory, InventoryMovement, Product

QUANTITY_PRECISION = Decimal("0.001")

class InventoryError(Exception):
    """Base exception for inventory business errors."""

class ProductNotFoundError(InventoryError):
    """Raised when a product does not exist."""

class InsufficientStockError(InventoryError):
    """Raised when requested stock exceeds availability."""

def _validate_quantity(value) -> Decimal:
    """Validate a positive quantity with at most three decimal places."""

    if isinstance(value, bool):
        raise ValueError("Quantity must be a number.")

    try:
        quantity = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError("Quantity must be a valid number.") from None

    if not quantity.is_finite() or quantity <= 0:
        raise ValueError("Quantity must be greater than zero.")

    if quantity != quantity.quantize(QUANTITY_PRECISION):
        raise ValueError(
            "Quantity cannot have more than three decimal places."
        )

    if quantity > Decimal("99999999999.999"):
        raise ValueError("Quantity exceeds the supported limit.")

    return quantity

def _change_stock(
    session: Session,
    product_id: int,
    quantity_delta: Decimal,
    movement_type: str,
    reason: str | None = None,
    reference_type: str | None = None,
    reference_id: str | None = None,
) -> Decimal:
    """
    Apply a stock movement inside the caller's transaction.
    The caller must commit or roll back the surrounding transaction.
    """

    if product_id <= 0:
        raise ValueError("Product ID must be a positive integer.")

    if not quantity_delta.is_finite() or quantity_delta == 0:
        raise ValueError("Stock movement must be nonzero.")

    product = session.get(Product, product_id)

    if product is None:
        raise ProductNotFoundError(
            f"Product with ID {product_id} does not exist."
        )

    # Ensure an inventory row exists for the product.
    inventory = session.get(Inventory, product_id)

    if inventory is None:
        inventory = Inventory(
            product_id=product_id,
            quantity=Decimal("0"),
        )
        session.add(inventory)
        session.flush()

    # Obtain the current row for this transaction.
    inventory = session.execute(
        select(Inventory)
        .where(Inventory.product_id == product_id)
        .with_for_update()
    ).scalar_one()

    current_quantity = Decimal(str(inventory.quantity))
    new_quantity = current_quantity + quantity_delta

    if new_quantity < 0:
        raise InsufficientStockError(
            f"Insufficient stock for {product.name}. "
            f"Available: {current_quantity}; "
            f"requested: {abs(quantity_delta)}."
        )

    if new_quantity > Decimal("99999999999.999"):
        raise ValueError("Resulting stock exceeds the supported limit.")

    inventory.quantity = new_quantity

    movement = InventoryMovement(
        product_id=product_id,
        quantity_delta=quantity_delta,
        balance_after=new_quantity,
        movement_type=movement_type,
        reason=reason,
        reference_type=reference_type,
        reference_id=(
            str(reference_id) if reference_id is not None else None
        ),
    )

    session.add(movement)
    session.flush()

    return new_quantity


def receive_stock(
    session: Session,
    product_id: int,
    quantity,
    reason: str | None = None,
    reference_type: str | None = None,
    reference_id: str | None = None,
) -> Decimal:
    """Add incoming stock and record the movement."""

    amount = _validate_quantity(quantity)

    with session.begin():
        return _change_stock(
            session=session,
            product_id=product_id,
            quantity_delta=amount,
            movement_type="RECEIPT",
            reason=reason,
            reference_type=reference_type,
            reference_id=reference_id,
        )


def remove_stock(
    session: Session,
    product_id: int,
    quantity,
    reason: str | None = None,
    reference_type: str | None = None,
    reference_id: str | None = None,
) -> Decimal:
    """Remove stock without allowing a negative balance."""

    amount = _validate_quantity(quantity)

    with session.begin():
        return _change_stock(
            session=session,
            product_id=product_id,
            quantity_delta=-amount,
            movement_type="ISSUE",
            reason=reason,
            reference_type=reference_type,
            reference_id=reference_id,
        )


def adjust_stock(
    session: Session,
    product_id: int,
    new_quantity,
    reason: str | None = None,
) -> Decimal:
    """Set stock to an absolute quantity, including zero."""

    if isinstance(new_quantity, bool):
        raise InventoryError("Stock quantity must be numeric.")

    try:
        target = Decimal(str(new_quantity))
    except Exception:
        raise InventoryError("Stock quantity must be numeric.") from None

    if not target.is_finite() or target < 0:
        raise InventoryError(
            "Stock quantity must be finite and cannot be negative."
        )

    if target > Decimal("99999999999.999"):
        raise InventoryError("Stock quantity exceeds the supported limit.")

    if target.as_tuple().exponent < -3:
        raise InventoryError(
            "Stock quantity cannot have more than three decimal places."
        )

    try:
        with session.begin():
            product = session.get(Product, product_id)

            if product is None:
                raise ProductNotFoundError(
                    f"Product with ID {product_id} was not found."
                )

            inventory = session.get(Inventory, product_id)
            current = (
                inventory.quantity
                if inventory is not None
                else Decimal("0")
            )

            difference = target - current

            if difference == 0:
                return target

            _change_stock(
                session=session,
                product_id=product_id,
                quantity_delta=difference,
                movement_type="ADJUSTMENT",
                reason=reason or "Manual stock adjustment",
            )

        return target

    except Exception:
        raise

def get_stock(
    session: Session,
    product_id: int,
) -> Decimal:
    """Return the current stock balance, or zero if none exists."""

    inventory = session.get(Inventory, product_id)

    if inventory is None:
        product = session.get(Product, product_id)

        if product is None:
            raise ProductNotFoundError(
                f"Product with ID {product_id} does not exist."
            )

        return Decimal("0")

    return Decimal(str(inventory.quantity))


def get_stock_movements(
    session: Session,
    product_id: int,
    limit: int = 100,
) -> list[InventoryMovement]:
    """Return recent stock movements, newest first."""

    if limit < 1 or limit > 1000:
        raise ValueError("Limit must be between 1 and 1000.")

    product = session.get(Product, product_id)

    if product is None:
        raise ProductNotFoundError(
            f"Product with ID {product_id} does not exist."
        )

    statement = (
        select(InventoryMovement)
        .where(InventoryMovement.product_id == product_id)
        .order_by(
            InventoryMovement.created_at.desc(),
            InventoryMovement.id.desc(),
        )
        .limit(limit)
    )

    return list(session.scalars(statement).all())