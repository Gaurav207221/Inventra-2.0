from __future__ import annotations

import argparse
import csv
import shutil
import sys

from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from sqlalchemy import delete, func, select, text


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets" / "retail_v2"

EXPECTED_DATABASE = (
    PROJECT_ROOT / "data" / "inventra_retail_v2_test.db"
).resolve()

BACKUP_DIR = PROJECT_ROOT / "backups"

ORGANIZATION_ID = 1

CONFIRMATION_TOKEN = "RETAIL-V2-TEST-ONLY"

sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# MODEL REGISTRATION
# ============================================================

from models import register_models

register_models()

from database.connection import DATABASE_PATH, SessionLocal

from models.organization import Organization
from models.supplier import Supplier
from models.product import Product
from models.inventory import Inventory, InventoryMovement
from models.sales import Sale, SaleItem
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.user import User
from models.audit_log import AuditLog


# ============================================================
# DATABASE SAFETY
# ============================================================

def verify_database():

    selected = Path(DATABASE_PATH).resolve()

    print("\n=== DATABASE SAFETY ===")
    print("Selected:", selected)
    print("Expected:", EXPECTED_DATABASE)

    if selected != EXPECTED_DATABASE:
        raise RuntimeError(
            "SAFETY STOP: Only inventra_retail_v2_test.db "
            "is permitted."
        )

    if not selected.is_file():
        raise FileNotFoundError(
            "Test database does not exist."
        )

    print("Database protection: PASSED")


# ============================================================
# CSV HELPERS
# ============================================================

def read_csv(filename):

    path = DATASET_DIR / filename

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        return list(csv.DictReader(file))


def decimal_value(value):

    return Decimal(str(value))


def parse_datetime(value):

    return datetime.strptime(
        value,
        "%Y-%m-%d %H:%M:%S"
    )


# ============================================================
# DATASET VALIDATION
# ============================================================

def validate_dataset():

    print("\n=== DATASET VALIDATION ===")

    suppliers = read_csv("suppliers.csv")
    products = read_csv("products.csv")
    sales_rows = read_csv("historical_sales.csv")

    if len(suppliers) != 8:
        raise ValueError("Expected exactly 8 suppliers.")

    if len(products) != 50:
        raise ValueError("Expected exactly 50 products.")

    supplier_codes = {
        row["supplier_code"] for row in suppliers
    }

    product_skus = {
        row["sku"] for row in products
    }

    barcodes = [
        row["barcode"] for row in products
    ]

    if len(product_skus) != 50:
        raise ValueError("Duplicate product SKUs.")

    if len(barcodes) != len(set(barcodes)):
        raise ValueError("Duplicate product barcodes.")

    # Validate supplier references and stock boundaries.
    for product in products:

        if product["preferred_supplier_code"] not in supplier_codes:
            raise ValueError(
                f"Invalid supplier reference: {product['sku']}"
            )

        minimum = int(product["min_stock"])
        maximum = int(product["max_stock"])
        current = int(product["current_stock"])

        if not minimum <= current <= maximum:
            raise ValueError(
                f"Invalid stock quantity: {product['sku']}"
            )

    # Group historical sales by invoice.
    invoices = defaultdict(list)

    for row in sales_rows:

        if row["sku"] not in product_skus:
            raise ValueError(
                f"Unknown sales SKU: {row['sku']}"
            )

        quantity = decimal_value(row["quantity"])
        unit_price = decimal_value(row["unit_price"])
        line_total = decimal_value(row["line_total"])

        if quantity <= 0:
            raise ValueError("Invalid sales quantity.")

        if unit_price < 0 or line_total < 0:
            raise ValueError("Invalid sales price.")

        calculated_line = (
            quantity * unit_price
        ).quantize(Decimal("0.01"))

        if calculated_line != line_total:
            raise ValueError(
                f"Line total mismatch: {row['invoice_number']}"
            )

        invoices[row["invoice_number"]].append(row)

    if len(invoices) != 6000:
        raise ValueError("Expected exactly 6,000 invoices.")

    if len(sales_rows) != 17833:
        raise ValueError("Unexpected sale-item count.")

    # Validate invoice totals.
    for invoice_number, lines in invoices.items():

        total = sum(
            (
                decimal_value(row["line_total"])
                for row in lines
            ),
            Decimal("0.00")
        )

        recorded_totals = {
            decimal_value(row["invoice_total"])
            for row in lines
        }

        if len(recorded_totals) != 1:
            raise ValueError(
                f"Inconsistent invoice total: {invoice_number}"
            )

        if total != next(iter(recorded_totals)):
            raise ValueError(
                f"Invoice total mismatch: {invoice_number}"
            )

    print("Suppliers:", len(suppliers))
    print("Products:", len(products))
    print("Invoices:", len(invoices))
    print("Sale items:", len(sales_rows))
    print("Dataset validation: PASSED")

    return suppliers, products, invoices


# ============================================================
# DATABASE SNAPSHOT
# ============================================================

def get_count(session, model):

    return session.scalar(
        select(func.count()).select_from(model)
    )


def database_snapshot(session):

    return {
        "organizations": get_count(session, Organization),
        "users": get_count(session, User),
        "audit_logs": get_count(session, AuditLog),
        "suppliers": get_count(session, Supplier),
        "products": get_count(session, Product),
        "inventory": get_count(session, Inventory),
        "inventory_movements": get_count(
            session, InventoryMovement
        ),
        "purchase_orders": get_count(
            session, PurchaseOrder
        ),
        "purchase_order_items": get_count(
            session, PurchaseOrderItem
        ),
        "sales": get_count(session, Sale),
        "sale_items": get_count(session, SaleItem),
    }


# ============================================================
# ORGANIZATION VERIFICATION
# ============================================================

def verify_organization(session):

    organization = session.get(
        Organization,
        ORGANIZATION_ID
    )

    if organization is None:
        raise RuntimeError(
            "Organization ID 1 does not exist."
        )

    admin = session.scalar(
        select(User).where(
            User.organization_id == ORGANIZATION_ID
        )
    )

    if admin is None:
        raise RuntimeError(
            "No user exists for organization ID 1."
        )

    print("\nOrganization:", organization.name)
    print("Organization ID:", organization.id)
    print("Existing user:", admin.username)


# ============================================================
# SAFE DATABASE BACKUP
# ============================================================

def create_test_backup():

    import sqlite3

    BACKUP_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_path = (
        BACKUP_DIR
        / f"inventra_retail_v2_before_import_{timestamp}.db"
    )

    source = sqlite3.connect(
        str(EXPECTED_DATABASE)
    )

    destination = sqlite3.connect(
        str(backup_path)
    )

    try:
        source.backup(destination)

    finally:
        destination.close()
        source.close()

    print("\nTest database backup created:")
    print(backup_path)

    return backup_path


# ============================================================
# DELETE OLD DEMO DATA
# ============================================================

def delete_old_dataset(session):

    print("\n=== REPLACING OLD DATASET ===")

    # All operations are scoped to organization 1.

    session.execute(
        delete(SaleItem).where(
            SaleItem.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(Sale).where(
            Sale.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(PurchaseOrderItem).where(
            PurchaseOrderItem.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(PurchaseOrder).where(
            PurchaseOrder.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(InventoryMovement).where(
            InventoryMovement.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(Inventory).where(
            Inventory.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(Product).where(
            Product.organization_id == ORGANIZATION_ID
        )
    )

    session.execute(
        delete(Supplier).where(
            Supplier.organization_id == ORGANIZATION_ID
        )
    )

    print("Old sales removed.")
    print("Old purchase orders removed.")
    print("Old inventory removed.")
    print("Old products removed.")
    print("Old suppliers removed.")

    print("Organization, users and audit logs preserved.")


# ============================================================
# IMPORT SUPPLIERS
# ============================================================

def import_suppliers(session, supplier_rows):

    supplier_map = {}

    for row in supplier_rows:

        supplier = Supplier(
            organization_id=ORGANIZATION_ID,
            name=row["name"],
            contact_person=row["contact_person"],
            email=row["email"],
            phone=row["phone"],
            address=row["address"],
            tax_id=row["tax_id"],
            is_active=True,
        )

        session.add(supplier)

        supplier_map[row["supplier_code"]] = supplier

    session.flush()

    print("Suppliers imported:", len(supplier_map))

    return supplier_map


# ============================================================
# IMPORT PRODUCTS
# ============================================================

def import_products(session, product_rows, supplier_map):

    product_map = {}

    for row in product_rows:

        supplier = supplier_map[
            row["preferred_supplier_code"]
        ]

        product = Product(
            organization_id=ORGANIZATION_ID,
            name=row["name"],
            sku=row["sku"],
            barcode=row["barcode"],
            description=row["description"],
            category=row["category"],
            unit=row["unit"],
            cost_price=decimal_value(row["cost_price"]),
            selling_price=decimal_value(
                row["selling_price"]
            ),
            min_stock=int(row["min_stock"]),
            max_stock=int(row["max_stock"]),
            preferred_supplier_id=supplier.id,
            is_active=True,
        )

        session.add(product)

        product_map[row["sku"]] = {
            "product": product,
            "current_stock": decimal_value(
                row["current_stock"]
            ),
        }

    session.flush()

    print("Products imported:", len(product_map))

    return product_map


# ============================================================
# INITIAL INVENTORY
# ============================================================

def import_inventory(session, product_map):

    for sku, details in product_map.items():

        product = details["product"]
        stock = details["current_stock"]

        inventory = Inventory(
            organization_id=ORGANIZATION_ID,
            product_id=product.id,
            quantity=stock,
        )

        movement = InventoryMovement(
            organization_id=ORGANIZATION_ID,
            product_id=product.id,
            quantity_delta=stock,
            balance_after=stock,
            movement_type="OPENING_STOCK",
            reference_type="DATASET_IMPORT",
            reference_id="RETAIL-V2-OPENING",
            reason="Initial stock for Retail Dataset 2.0",
        )

        session.add(inventory)
        session.add(movement)

    session.flush()

    print("Inventory records imported:", len(product_map))
    print("Opening stock movements imported:", len(product_map))


# ============================================================
# IMPORT HISTORICAL SALES
# ============================================================

def import_historical_sales(
    session,
    invoices,
    product_map
):

    print("\nImporting historical invoices...")

    sale_objects = []

    for invoice_number, lines in invoices.items():

        first = lines[0]

        total_amount = sum(
            (
                decimal_value(row["line_total"])
                for row in lines
            ),
            Decimal("0.00")
        )

        sale = Sale(
            organization_id=ORGANIZATION_ID,
            invoice_number=invoice_number,
            customer_name=first["customer_name"],
            total_amount=total_amount,
            status=first["status"],
            created_at=parse_datetime(first["sale_date"]),
        )

        for row in lines:

            product = product_map[row["sku"]]["product"]

            sale_item = SaleItem(
                organization_id=ORGANIZATION_ID,
                product_id=product.id,
                quantity=decimal_value(row["quantity"]),
                unit_price=decimal_value(row["unit_price"]),
                line_total=decimal_value(row["line_total"]),
            )

            sale.items.append(sale_item)

        sale_objects.append(sale)

    session.add_all(sale_objects)

    session.flush()

    print("Historical invoices imported:", len(sale_objects))

    print(
        "Historical sale items imported:",
        sum(len(sale.items) for sale in sale_objects)
    )

    print("Current inventory was not modified.")


# ============================================================
# POST-IMPORT VERIFICATION
# ============================================================

def verify_import(session, product_map, expected_audit_count):

    print("\n=== POST-IMPORT VERIFICATION ===")

    counts = database_snapshot(session)

    expected = {
        "organizations": 1,
        "suppliers": 8,
        "products": 50,
        "inventory": 50,
        "inventory_movements": 50,
        "purchase_orders": 0,
        "purchase_order_items": 0,
        "sales": 6000,
        "sale_items": 17833,
        "audit_logs": expected_audit_count,
    }

    for table, expected_count in expected.items():

        actual = counts[table]

        print(
            f"{table}: {actual} "
            f"(expected {expected_count})"
        )

        if actual != expected_count:
            raise RuntimeError(
                f"Verification failed for {table}"
            )

    # Verify every tenant table belongs to organization 1.
    tenant_models = [
        Supplier,
        Product,
        Inventory,
        InventoryMovement,
        PurchaseOrder,
        PurchaseOrderItem,
        Sale,
        SaleItem,
    ]

    for model in tenant_models:

        wrong_org_count = session.scalar(
            select(func.count())
            .select_from(model)
            .where(
                model.organization_id != ORGANIZATION_ID
            )
        )

        if wrong_org_count:
            raise RuntimeError(
                f"Organization mismatch in {model.__tablename__}"
            )

    # Verify current stock exactly matches CSV values.
    for sku, details in product_map.items():

        product = details["product"]

        inventory = session.get(
            Inventory,
            product.id
        )

        if inventory is None:
            raise RuntimeError(
                f"Missing inventory: {sku}"
            )

        if Decimal(str(inventory.quantity)) != details["current_stock"]:
            raise RuntimeError(
                f"Stock mismatch: {sku}"
            )

    # Verify invoice totals in the database.
    invoice_errors = session.execute(
        text("""
            SELECT s.invoice_number
            FROM sales s
            JOIN sale_items si ON si.sale_id = s.id
            WHERE s.organization_id = :org_id
            GROUP BY s.id
            HAVING ABS(
                s.total_amount - SUM(si.line_total)
            ) > 0.01
        """),
        {"org_id": ORGANIZATION_ID}
    ).fetchall()

    if invoice_errors:
        raise RuntimeError(
            "Historical invoice total verification failed."
        )

    # SQLite integrity checks.
    integrity = session.execute(
        text("PRAGMA integrity_check")
    ).scalar_one()

    if integrity != "ok":
        raise RuntimeError(
            f"SQLite integrity failure: {integrity}"
        )

    foreign_keys = session.execute(
        text("PRAGMA foreign_key_check")
    ).fetchall()

    if foreign_keys:
        raise RuntimeError(
            f"Foreign-key violations: {foreign_keys}"
        )

    print("\nOrganization ownership: PASSED")
    print("Inventory quantities: PASSED")
    print("Invoice totals: PASSED")
    print("SQLite integrity: PASSED")
    print("Foreign-key integrity: PASSED")


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Inventra Retail Dataset 2.0 Importer"
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Apply replacement to the isolated test database."
    )

    parser.add_argument(
        "--confirm-replace",
        type=str,
        default=None,
        help="Required confirmation token for replacement."
    )

    args = parser.parse_args()

    print("=" * 55)
    print("INVENTRA RETAIL DATASET 2.0")
    print("SAFE DATABASE LOADER")
    print("=" * 55)

    verify_database()

    suppliers, products, invoices = validate_dataset()

    with SessionLocal() as session:

        verify_organization(session)

        before = database_snapshot(session)

        print("\n=== CURRENT DATABASE COUNTS ===")

        for table, count in before.items():
            print(f"{table}: {count}")

        print("\n=== REPLACEMENT PLAN ===")

        print("Delete old sales and sale items.")
        print("Delete old purchase orders and items.")
        print("Delete old inventory and movements.")
        print("Delete old products and suppliers.")
        print("Import 8 suppliers.")
        print("Import 50 products.")
        print("Import 50 inventory records.")
        print("Import 50 opening-stock movements.")
        print("Import 6,000 historical invoices.")
        print("Import 17,833 historical sale items.")

        print("\nPRESERVE:")
        print("- Organization")
        print("- Existing users and admin")
        print("- Existing audit logs")

        if not args.apply:

            print("\nMODE: DRY RUN")
            print("No database changes made.")

            return

        if args.confirm_replace != CONFIRMATION_TOKEN:

            raise RuntimeError(
                "Replacement confirmation token is missing or invalid."
            )

        print("\nMODE: APPLY")

        # Backup only the isolated test database.
        backup_path = create_test_backup()

        try:

            # Entire replacement is ONE transaction.
            with SessionLocal.begin() as session:

                verify_organization(session)

                current_audit_count = get_count(
                    session,
                    AuditLog
                )

                delete_old_dataset(session)

                supplier_map = import_suppliers(
                    session,
                    suppliers
                )

                product_map = import_products(
                    session,
                    products,
                    supplier_map
                )

                import_inventory(
                    session,
                    product_map
                )

                import_historical_sales(
                    session,
                    invoices,
                    product_map
                )

                verify_import(
                    session,
                    product_map,
                    current_audit_count
                )

            print("\n========================================")
            print("RETAIL DATASET 2.0 IMPORT SUCCESSFUL")
            print("========================================")

            print("Products: 50")
            print("Suppliers: 8")
            print("Invoices: 6,000")
            print("Sale items: 17,833")
            print("Inventory records: 50")
            print("Historical sales changed stock: NO")

            print("\nTest database backup:")
            print(backup_path)

        except Exception:

            print("\nIMPORT FAILED.")
            print("The database transaction has been rolled back.")
            print("Test backup retained:")
            print(backup_path)

            raise


if __name__ == "__main__":
    main()