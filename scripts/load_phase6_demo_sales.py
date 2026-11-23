from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path

# Connect to Inventra Production project
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from models import register_models
register_models()

from database.connection import SessionLocal
from models.product import Product
from models.sales import Sale, SaleItem
from sqlalchemy import select


CSV_PATH = Path(__file__).resolve().parent / "phase6_demo_sales_180d.csv"


def load_rows():
    grouped = defaultdict(list)

    with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            grouped[row["invoice_number"]].append(row)

    return grouped


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--backdate-products", action="store_true")

    args = parser.parse_args()

    if args.backdate_products and not args.apply:
        parser.error("--backdate-products requires --apply")

    if not CSV_PATH.exists():
        raise SystemExit(f"Dataset not found: {CSV_PATH}")

    grouped = load_rows()

    if not grouped:
        raise SystemExit("Dataset is empty.")

    all_rows = [row for lines in grouped.values() for row in lines]

    start = min(
        datetime.strptime(row["sale_date"], "%Y-%m-%d %H:%M:%S")
        for row in all_rows
    )

    end = max(
        datetime.strptime(row["sale_date"], "%Y-%m-%d %H:%M:%S")
        for row in all_rows
    )

    print(f"Database: {PROJECT_ROOT / 'data'}")
    print(f"CSV: {CSV_PATH}")
    print(f"Invoices: {len(grouped):,}")
    print(f"Invoice lines: {len(all_rows):,}")
    print(f"Products: {len({r['sku'] for r in all_rows})}")
    print(f"Dates: {start:%Y-%m-%d} to {end:%Y-%m-%d}")
    print("Mode:", "APPLY" if args.apply else "DRY RUN")
    print("Product date adjustment:", "YES" if args.backdate_products else "NO")

    # Entire operation uses one transaction.
    with SessionLocal.begin() as session:

        products = {
            product.sku: product
            for product in session.scalars(
                select(Product).where(
                    Product.sku.in_({row["sku"] for row in all_rows})
                )
            ).all()
        }

        missing = sorted(
            {row["sku"] for row in all_rows} - set(products)
        )

        if missing:
            raise SystemExit(f"Missing product SKUs: {missing}")

        existing = set(
            session.scalars(
                select(Sale.invoice_number).where(
                    Sale.invoice_number.in_(list(grouped))
                )
            ).all()
        )

        if existing:
            raise SystemExit(
                f"{len(existing)} invoice conflicts found. Import cancelled."
            )

        print(f"Matched products: {len(products)}")
        print(f"Existing invoice conflicts: {len(existing)}")

        if not args.apply:
            print("Dry run successful. No data inserted.")
            return

        if args.backdate_products:
            for product in products.values():
                if product.created_at and product.created_at > start:
                    product.created_at = start - timedelta(seconds=1)

        for invoice_number, lines in grouped.items():

            first = lines[0]

            sale = Sale(
                invoice_number=invoice_number,
                customer_name=first["customer_name"],
                status=first["status"],
                created_at=datetime.strptime(
                    first["sale_date"], "%Y-%m-%d %H:%M:%S"
                ),
                total_amount=sum(
                    (Decimal(line["line_total"]) for line in lines),
                    Decimal("0.00"),
                ),
            )

            for line in lines:
                sale.items.append(
                    SaleItem(
                        product_id=products[line["sku"]].id,
                        quantity=Decimal(line["quantity"]),
                        unit_price=Decimal(line["unit_price"]),
                        line_total=Decimal(line["line_total"]),
                    )
                )

            session.add(sale)

    print(f"Successfully imported {len(grouped):,} invoices.")
    print("Inventory quantities and inventory movements were not modified.")


if __name__ == "__main__":
    main()