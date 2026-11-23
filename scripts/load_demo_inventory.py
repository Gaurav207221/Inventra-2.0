"""
Load the Inventra demo inventory CSV into the existing SQLite database.

Run from the project root:
    python scripts/load_demo_inventory.py

Place the CSV at either:
    data/inventra_demo_inventory_dataset.csv
or:
    inventra_demo_inventory_dataset.csv

Safe to re-run: existing products (matching SKU or barcode) are skipped.
Existing product stock is never overwritten.
"""
import csv
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sqlalchemy import or_, select  # noqa: E402

from database.connection import SessionLocal  # noqa: E402
from models.inventory import Inventory, InventoryMovement  # noqa: E402
from models.product import Product  # noqa: E402
from services.product_service import create_product, DuplicateProductError  # noqa: E402


CSV_CANDIDATES = [
    PROJECT_ROOT / "data" / "inventra_demo_inventory_dataset.csv",
    PROJECT_ROOT / "inventra_demo_inventory_dataset.csv",
    PROJECT_ROOT / "data" / "demo_inventory_dataset.csv",
]


def find_csv() -> Path:
    for candidate in CSV_CANDIDATES:
        if candidate.is_file():
            return candidate
    expected = "\n".join(f"  - {path}" for path in CSV_CANDIDATES)
    raise FileNotFoundError(
        "Could not find the demo inventory CSV. Put it in one of these locations:\n"
        + expected
    )


def decimal_value(value, field_name: str) -> Decimal:
    try:
        number = Decimal(str(value).strip())
    except (InvalidOperation, ValueError, TypeError):
        raise ValueError(f"{field_name} must be a valid number: {value!r}") from None
    if not number.is_finite() or number < 0:
        raise ValueError(f"{field_name} must be finite and non-negative: {value!r}")
    return number


def int_value(value, field_name: str) -> int:
    try:
        number = int(str(value).strip())
    except (ValueError, TypeError):
        raise ValueError(f"{field_name} must be a whole number: {value!r}") from None
    if number < 0:
        raise ValueError(f"{field_name} cannot be negative.")
    return number


def main() -> None:
    csv_path = find_csv()
    print(f"Project: {PROJECT_ROOT}")
    print(f"Database: {PROJECT_ROOT / 'data' / 'inventra.db'}")
    print(f"CSV: {csv_path}")
    print("Loading demo products...")

    added = 0
    skipped = 0
    failed = 0

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {
            "sku", "name", "barcode", "category", "description", "unit",
            "cost_price", "selling_price", "min_stock", "max_stock", "current_stock",
        }
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"CSV is missing required columns: {', '.join(sorted(missing))}")

        with SessionLocal() as session:
            for line_number, row in enumerate(reader, start=2):
                try:
                    sku = (row.get("sku") or "").strip()
                    barcode = (row.get("barcode") or "").strip() or None
                    name = (row.get("name") or "").strip()

                    if not sku or not name:
                        raise ValueError("SKU and name are required.")

                    duplicate_conditions = [Product.sku == sku]
                    if barcode:
                        duplicate_conditions.append(Product.barcode == barcode)

                    existing = session.scalar(
                        select(Product).where(or_(*duplicate_conditions))
                    )
                    if existing:
                        print(f"SKIP  {sku}: product already exists ({existing.name})")
                        skipped += 1
                        continue

                    min_stock = int_value(row.get("min_stock"), "min_stock")
                    max_stock = int_value(row.get("max_stock"), "max_stock")
                    current_stock = decimal_value(row.get("current_stock"), "current_stock")
                    if max_stock < min_stock:
                        raise ValueError("max_stock cannot be lower than min_stock.")

                    # The existing service validates fields and creates the zero-stock
                    # Inventory row. It commits internally, so use a fresh session after
                    # creating the product before setting its opening demo balance.
                    product = create_product(
                        session,
                        name=name,
                        sku=sku,
                        barcode=barcode,
                        description=(row.get("description") or "").strip() or None,
                        category=(row.get("category") or "").strip() or None,
                        unit=(row.get("unit") or "unit").strip() or "unit",
                        cost_price=decimal_value(row.get("cost_price"), "cost_price"),
                        selling_price=decimal_value(row.get("selling_price"), "selling_price"),
                        min_stock=min_stock,
                        max_stock=max_stock,
                    )

                    # create_product commits; refresh the product/inventory in this session.
                    inventory = session.get(Inventory, product.id)
                    if inventory is None:
                        inventory = Inventory(
                            product_id=product.id,
                            quantity=Decimal("0"),
                        )
                        session.add(inventory)
                        session.flush()

                    inventory.quantity = current_stock
                    if current_stock > 0:
                        session.add(
                            InventoryMovement(
                                product_id=product.id,
                                quantity_delta=current_stock,
                                balance_after=current_stock,
                                movement_type="opening_balance",
                                reference_type="demo_dataset",
                                reference_id=sku,
                                reason="Initial stock loaded from Inventra demo dataset.",
                            )
                        )
                    session.commit()
                    print(f"ADDED {sku}: {name} | stock={current_stock}")
                    added += 1

                except DuplicateProductError as exc:
                    session.rollback()
                    print(f"SKIP  line {line_number}: {exc}")
                    skipped += 1
                except Exception as exc:
                    session.rollback()
                    print(f"ERROR line {line_number}: {exc}")
                    failed += 1

    print("\nImport complete.")
    print(f"Added:   {added}")
    print(f"Skipped: {skipped}")
    print(f"Failed:  {failed}")
    if failed:
        print("Review the errors above before testing the Copilot.")


if __name__ == "__main__":
    main()
