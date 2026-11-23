from decimal import Decimal, InvalidOperation
from sqlalchemy import or_, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session
from models.product import Product

class ProductServiceError(Exception):
    """Base exception for product service operations."""

class ProductNotFoundError(ProductServiceError):
    """Raised when a product cannot be found."""

class DuplicateProductError(ProductServiceError):
    """Raised when a SKU or barcode already exists."""

class ProductValidationError(ProductServiceError):
    """Raised when product information is invalid."""

def _to_decimal(value, field_name: str) -> Decimal:
    """Convert a price into a valid non-negative Decimal."""

    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError, TypeError):
        raise ProductValidationError(
            f"{field_name} must be a valid number."
        ) from None

    if not result.is_finite() or result < 0:
        raise ProductValidationError(
            f"{field_name} must be a finite, non-negative number."
        )

    if result.as_tuple().exponent < -2:
        raise ProductValidationError(
            f"{field_name} cannot have more than two decimal places."
        )

    if result > Decimal("9999999999.99"):
        raise ProductValidationError(
            f"{field_name} exceeds the maximum supported price."
        )

    return result


def _validate_text(value, field_name: str, required: bool = True):
    """Normalize and validate a text field."""

    if value is None:
        value = ""

    if not isinstance(value, str):
        raise ProductValidationError(
            f"{field_name} must be text."
        )

    value = value.strip()

    if required and not value:
        raise ProductValidationError(
            f"{field_name} is required."
        )

    return value or None


def _validate_stock_level(value, field_name: str) -> int:
    """Validate an integer stock threshold."""

    if isinstance(value, bool) or not isinstance(value, int):
        raise ProductValidationError(
            f"{field_name} must be a whole number."
        )

    if not 0 <= value <= 2_147_483_647:
        raise ProductValidationError(
            f"{field_name} must be between 0 and 2,147,483,647."
        )

    return value


def create_product(
    session: Session,
    *,
    name: str,
    sku: str,
    barcode: str | None = None,
    description: str | None = None,
    category: str | None = None,
    unit: str = "pcs",
    cost_price=0,
    selling_price=0,
    min_stock: int = 0,
    max_stock: int = 100,
    preferred_supplier_id: int | None = None,
) -> Product:
    """Create a product and initialize its inventory record."""

    name = _validate_text(name, "Product name")
    sku = _validate_text(sku, "SKU")
    barcode = _validate_text(barcode, "Barcode", required=False)
    description = _validate_text(
        description, "Description", required=False
    )
    category = _validate_text(
        category, "Category", required=False
    )
    unit = _validate_text(unit, "Unit")

    cost_price = _to_decimal(cost_price, "Cost price")
    selling_price = _to_decimal(selling_price, "Selling price")
    min_stock = _validate_stock_level(min_stock, "Minimum stock")
    max_stock = _validate_stock_level(max_stock, "Maximum stock")

    if max_stock < min_stock:
        raise ProductValidationError(
            "Maximum stock cannot be less than minimum stock."
        )

    if preferred_supplier_id is not None:
        if (
            isinstance(preferred_supplier_id, bool)
            or not isinstance(preferred_supplier_id, int)
            or preferred_supplier_id <= 0
        ):
            raise ProductValidationError(
                "Preferred supplier ID must be a positive integer."
            )

    duplicate_conditions = [Product.sku == sku]

    if barcode:
        duplicate_conditions.append(Product.barcode == barcode)

    existing = session.scalar(
        select(Product).where(or_(*duplicate_conditions))
    )

    if existing:
        if existing.sku == sku:
            raise DuplicateProductError(
                f"SKU '{sku}' already exists."
            )

        raise DuplicateProductError(
            f"Barcode '{barcode}' already exists."
        )

    product = Product(
        name=name,
        sku=sku,
        barcode=barcode,
        description=description,
        category=category,
        unit=unit,
        cost_price=cost_price,
        selling_price=selling_price,
        min_stock=min_stock,
        max_stock=max_stock,
        preferred_supplier_id=preferred_supplier_id,
        is_active=True,
    )

    try:
        session.add(product)
        session.flush()

        # Initialize stock at zero for the new product.
        from models.inventory import Inventory

        session.add(
            Inventory(
                product_id=product.id,
                quantity=Decimal("0"),
            )
        )

        session.flush()
        session.commit()

        return product

    except IntegrityError as exc:
        session.rollback()
        raise DuplicateProductError(
            "The product could not be created because a unique "
            "value or database constraint was violated."
        ) from exc

    except Exception:
        session.rollback()
        raise


def get_product(session: Session, product_id: int) -> Product:
    """Retrieve a product by its ID."""

    if isinstance(product_id, bool) or not isinstance(product_id, int):
        raise ProductValidationError(
            "Product ID must be an integer."
        )

    product = session.get(Product, product_id)

    if product is None:
        raise ProductNotFoundError(
            f"Product with ID {product_id} was not found."
        )

    return product


def get_product_by_sku(session: Session, sku: str) -> Product:
    """Retrieve a product using its SKU."""

    sku = _validate_text(sku, "SKU")

    product = session.scalar(
        select(Product).where(Product.sku == sku)
    )

    if product is None:
        raise ProductNotFoundError(
            f"No product found with SKU '{sku}'."
        )

    return product


def get_product_by_barcode(
    session: Session,
    barcode: str,
) -> Product:
    """Retrieve a product using its barcode."""

    barcode = _validate_text(barcode, "Barcode")

    product = session.scalar(
        select(Product).where(Product.barcode == barcode)
    )

    if product is None:
        raise ProductNotFoundError(
            f"No product found with barcode '{barcode}'."
        )

    return product


def list_products(
    session: Session,
    *,
    search: str | None = None,
    category: str | None = None,
    active_only: bool = True,
    limit: int = 100,
    offset: int = 0,
) -> list[Product]:
    """List products with optional filtering and pagination."""

    if isinstance(limit, bool) or not isinstance(limit, int):
        raise ProductValidationError("Limit must be an integer.")

    if not 1 <= limit <= 500:
        raise ProductValidationError(
            "Limit must be between 1 and 500."
        )

    if isinstance(offset, bool) or not isinstance(offset, int):
        raise ProductValidationError("Offset must be an integer.")

    if offset < 0:
        raise ProductValidationError(
            "Offset cannot be negative."
        )

    query = select(Product)

    if active_only:
        query = query.where(Product.is_active.is_(True))

    if search and search.strip():
        term = f"%{search.strip()}%"
        query = query.where(
            or_(
                Product.name.ilike(term),
                Product.sku.ilike(term),
                Product.barcode.ilike(term),
            )
        )

    if category and category.strip():
        query = query.where(
            Product.category == category.strip()
        )

    query = query.order_by(Product.name).limit(limit).offset(offset)

    return list(session.scalars(query).all())


def update_product(
    session: Session,
    product_id: int,
    **changes,
) -> Product:
    """Update permitted product fields."""

    allowed_fields = {
        "name",
        "sku",
        "barcode",
        "description",
        "category",
        "unit",
        "cost_price",
        "selling_price",
        "min_stock",
        "max_stock",
        "preferred_supplier_id",
    }

    unknown_fields = set(changes) - allowed_fields

    if unknown_fields:
        raise ProductValidationError(
            f"Unsupported fields: {', '.join(sorted(unknown_fields))}"
        )

    product = get_product(session, product_id)

    if not changes:
        return product

    text_fields = {
        "name",
        "sku",
        "barcode",
        "description",
        "category",
        "unit",
    }

    optional_text_fields = {
        "barcode",
        "description",
        "category",
    }

    price_fields = {"cost_price", "selling_price"}
    stock_fields = {"min_stock", "max_stock"}

    for field, value in changes.items():
        if field in text_fields:
            value = _validate_text(
                value,
                field,
                required=field not in optional_text_fields,
            )
        elif field in price_fields:
            value = _to_decimal(value, field)
        elif field in stock_fields:
            value = _validate_stock_level(value, field)
        elif field == "preferred_supplier_id":
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ProductValidationError(
                    "Preferred supplier ID must be a positive integer."
                )

        setattr(product, field, value)

    if product.max_stock < product.min_stock:
        raise ProductValidationError(
            "Maximum stock cannot be less than minimum stock."
        )

    try:
        session.flush()
        session.commit()
        return product

    except IntegrityError as exc:
        session.rollback()
        raise DuplicateProductError(
            "The update conflicts with an existing unique value "
            "or database constraint."
        ) from exc

    except Exception:
        session.rollback()
        raise


def deactivate_product(
    session: Session,
    product_id: int,
) -> Product:
    """Deactivate a product without deleting its history."""

    product = get_product(session, product_id)
    product.is_active = False

    try:
        session.commit()
        return product
    except Exception:
        session.rollback()
        raise