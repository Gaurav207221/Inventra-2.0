import csv
import json
import random
from collections import Counter
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path


# CONFIGURATION
SEED = 20261114
START_DATE = date(2023, 11, 14)
END_DATE = date(2026, 11, 13)
INVOICE_COUNT = 6000

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "datasets" / "retail_v2"

rng = random.Random(SEED)



# SUPPLIERS
SUPPLIERS = [
    ("SUP-001", "FreshFlow Distributors", "Aarav Kulkarni", "orders@freshflow.example", "9876501001", "Pune"),
    ("SUP-002", "Western Beverages Co.", "Neha Patil", "sales@westernbev.example", "9876501002", "Mumbai"),
    ("SUP-003", "DailyNeeds Wholesale", "Rohan Shah", "supply@dailyneeds.example", "9876501003", "Nashik"),
    ("SUP-004", "Prime Pantry Suppliers", "Meera Joshi", "orders@primepantry.example", "9876501004", "Kolhapur"),
    ("SUP-005", "DairyVale Foods", "Ishaan Deshmukh", "sales@dairyvale.example", "9876501005", "Satara"),
    ("SUP-006", "CarePlus Distributors", "Ananya More", "trade@careplus.example", "9876501006", "Pune"),
    ("SUP-007", "HomeBright Traders", "Kabir Nair", "orders@homebright.example", "9876501007", "Thane"),
    ("SUP-008", "Bake & Freeze Supply", "Sara Khan", "supply@bakefreeze.example", "9876501008", "Mumbai"),
]



# PRODUCT CATALOG
# category, prefix, name, unit, cost, selling,
# minimum stock, maximum stock, supplier index,
# demand weight, seasonality

PRODUCTS = [
    # BEVERAGES: 8
    ("Beverages", "BEV", "Packaged Drinking Water 1L", "bottle", 8, 12, 20, 120, 0, 1.5, "summer"),
    ("Beverages", "BEV", "Packaged Drinking Water 500ml", "bottle", 5, 8, 24, 150, 0, 1.35, "summer"),
    ("Beverages", "BEV", "Cola Soft Drink 750ml", "bottle", 28, 40, 12, 90, 1, 1.2, "summer"),
    ("Beverages", "BEV", "Orange Soft Drink 750ml", "bottle", 27, 38, 12, 90, 1, 0.85, "summer"),
    ("Beverages", "BEV", "Mango Drink 1L", "bottle", 42, 60, 10, 75, 1, 0.95, "summer"),
    ("Beverages", "BEV", "Lemon Soda 300ml", "bottle", 18, 25, 12, 90, 1, 0.8, "summer"),
    ("Beverages", "BEV", "Instant Coffee 100g", "pack", 95, 135, 8, 55, 2, 0.55, "winter"),
    ("Beverages", "BEV", "Tea Powder 250g", "pack", 92, 125, 10, 65, 2, 0.9, "winter"),

    # SNACKS: 7
    ("Snacks", "SNK", "Potato Chips Classic 50g", "pack", 14, 20, 15, 100, 2, 1.45, "steady"),
    ("Snacks", "SNK", "Potato Chips Masala 50g", "pack", 14, 20, 15, 100, 2, 1.2, "steady"),
    ("Snacks", "SNK", "Cream Biscuits 100g", "pack", 18, 25, 15, 110, 7, 1.3, "steady"),
    ("Snacks", "SNK", "Chocolate Bar 40g", "piece", 18, 25, 12, 90, 7, 1.1, "steady"),
    ("Snacks", "SNK", "Salted Peanuts 100g", "pack", 30, 42, 10, 70, 2, 0.75, "steady"),
    ("Snacks", "SNK", "Banana Chips 150g", "pack", 38, 55, 8, 60, 2, 0.7, "steady"),
    ("Snacks", "SNK", "Instant Noodles 70g", "pack", 11, 15, 20, 140, 2, 1.55, "steady"),

    # GROCERY & STAPLES: 8
    ("Grocery & Staples", "GRC", "Wheat Flour 5kg", "bag", 175, 210, 8, 60, 3, 0.85, "steady"),
    ("Grocery & Staples", "GRC", "Basmati Rice 5kg", "bag", 390, 465, 6, 45, 3, 0.7, "steady"),
    ("Grocery & Staples", "GRC", "Toor Dal 1kg", "pack", 118, 145, 8, 55, 3, 0.8, "steady"),
    ("Grocery & Staples", "GRC", "Sugar 1kg", "pack", 42, 50, 12, 80, 3, 0.9, "steady"),
    ("Grocery & Staples", "GRC", "Salt 1kg", "pack", 16, 22, 15, 100, 3, 0.75, "steady"),
    ("Grocery & Staples", "GRC", "Sunflower Oil 1L", "bottle", 112, 135, 10, 70, 3, 0.95, "steady"),
    ("Grocery & Staples", "GRC", "Poha 500g", "pack", 28, 38, 10, 75, 3, 0.65, "steady"),
    ("Grocery & Staples", "GRC", "Besan 500g", "pack", 42, 55, 8, 60, 3, 0.6, "steady"),

    # DAIRY: 6
    ("Dairy Products", "DAI", "Toned Milk 1L", "packet", 48, 56, 20, 130, 4, 1.7, "steady"),
    ("Dairy Products", "DAI", "Curd 400g", "cup", 32, 40, 12, 80, 4, 1.05, "summer"),
    ("Dairy Products", "DAI", "Butter 100g", "pack", 48, 58, 8, 50, 4, 0.65, "steady"),
    ("Dairy Products", "DAI", "Cheese Slices 200g", "pack", 92, 115, 6, 40, 4, 0.55, "steady"),
    ("Dairy Products", "DAI", "Paneer 200g", "pack", 72, 90, 8, 45, 4, 0.7, "steady"),
    ("Dairy Products", "DAI", "Flavoured Yogurt 100g", "cup", 18, 25, 10, 70, 4, 0.6, "summer"),

    # PERSONAL CARE: 6
    ("Personal Care", "PER", "Bathing Soap 100g", "piece", 28, 38, 12, 90, 5, 1.0, "steady"),
    ("Personal Care", "PER", "Shampoo 180ml", "bottle", 92, 120, 8, 55, 5, 0.75, "steady"),
    ("Personal Care", "PER", "Toothpaste 150g", "tube", 68, 85, 10, 65, 5, 0.9, "steady"),
    ("Personal Care", "PER", "Toothbrush Medium", "piece", 22, 30, 10, 70, 5, 0.65, "steady"),
    ("Personal Care", "PER", "Hair Oil 200ml", "bottle", 78, 99, 8, 55, 5, 0.55, "steady"),
    ("Personal Care", "PER", "Handwash Refill 200ml", "pack", 42, 55, 8, 55, 5, 0.6, "steady"),

    # HOUSEHOLD: 6
    ("Household & Cleaning", "HOM", "Dishwash Liquid 500ml", "bottle", 72, 95, 8, 55, 6, 0.75, "steady"),
    ("Household & Cleaning", "HOM", "Laundry Detergent 1kg", "pack", 88, 110, 10, 70, 6, 0.9, "steady"),
    ("Household & Cleaning", "HOM", "Floor Cleaner 1L", "bottle", 92, 120, 8, 50, 6, 0.55, "monsoon"),
    ("Household & Cleaning", "HOM", "Toilet Cleaner 500ml", "bottle", 68, 89, 8, 50, 6, 0.5, "steady"),
    ("Household & Cleaning", "HOM", "Garbage Bags 30pcs", "pack", 48, 65, 8, 55, 6, 0.45, "steady"),
    ("Household & Cleaning", "HOM", "Paper Towels 2-roll", "pack", 58, 75, 8, 50, 6, 0.5, "steady"),

    # BAKERY: 5
    ("Bakery", "BAK", "White Bread 400g", "loaf", 28, 35, 12, 75, 7, 1.0, "steady"),
    ("Bakery", "BAK", "Brown Bread 400g", "loaf", 34, 42, 8, 50, 7, 0.55, "steady"),
    ("Bakery", "BAK", "Pav 6pcs", "pack", 24, 30, 10, 65, 7, 0.85, "steady"),
    ("Bakery", "BAK", "Rusk 200g", "pack", 38, 48, 8, 55, 7, 0.6, "winter"),
    ("Bakery", "BAK", "Muffin 2pcs", "pack", 42, 55, 6, 40, 7, 0.45, "steady"),

    # FROZEN FOODS: 4
    ("Frozen Foods", "FRZ", "Frozen Green Peas 500g", "pack", 68, 85, 6, 40, 7, 0.55, "monsoon"),
    ("Frozen Foods", "FRZ", "Frozen French Fries 500g", "pack", 105, 135, 6, 40, 7, 0.65, "steady"),
    ("Frozen Foods", "FRZ", "Frozen Sweet Corn 500g", "pack", 62, 79, 6, 40, 7, 0.45, "monsoon"),
    ("Frozen Foods", "FRZ", "Vanilla Ice Cream 500ml", "tub", 105, 135, 6, 40, 7, 0.8, "summer"),
]



# HELPER FUNCTIONS
def money(value):
    return str(
        Decimal(str(value)).quantize(
            Decimal("0.01"),
            rounding=ROUND_HALF_UP
        )
    )


def write_csv(filename, rows):
    path = OUTPUT_DIR / filename

    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def generate_barcode(number):
    base = f"890{number:09d}"

    checksum = (
        10 - sum(
            int(digit) * (1 if index % 2 == 0 else 3)
            for index, digit in enumerate(base)
        ) % 10
    ) % 10

    return base + str(checksum)


def seasonal_factor(day, season):
    if season == "summer":
        return 1.35 if day.month in (3, 4, 5) else (
            0.82 if day.month in (7, 8, 9) else 1
        )

    if season == "winter":
        return 1.22 if day.month in (11, 12, 1) else 0.92

    if season == "monsoon":
        return 1.25 if day.month in (6, 7, 8, 9) else 0.92

    return 1



# GENERATE SUPPLIERS
def generate_suppliers():
    rows = []

    for index, supplier in enumerate(SUPPLIERS, start=1):
        code, name, contact, email, phone, address = supplier

        rows.append({
            "supplier_code": code,
            "name": name,
            "contact_person": contact,
            "email": email,
            "phone": phone,
            "address": address,
            "tax_id": f"27DEMO{index:05d}A1Z{index % 10}",
            "is_active": "true",
        })

    return rows



# GENERATE PRODUCTS AND CURRENT STOCK
def generate_products():
    rows = []
    metadata = []
    counters = Counter()

    for index, spec in enumerate(PRODUCTS, start=1):
        (
            category, prefix, name, unit,
            cost, price, minimum, maximum,
            supplier_index, weight, season
        ) = spec

        counters[prefix] += 1
        sku = f"{prefix}-{counters[prefix]:03d}"

        current_stock = rng.randint(
            max(minimum + 5, 15),
            maximum
        )

        rows.append({
            "sku": sku,
            "name": name,
            "barcode": generate_barcode(index),
            "description": f"Synthetic demo retail product: {name}.",
            "category": category,
            "unit": unit,
            "cost_price": money(cost),
            "selling_price": money(price),
            "min_stock": minimum,
            "max_stock": maximum,
            "preferred_supplier_code": SUPPLIERS[supplier_index][0],
            "current_stock": current_stock,
            "is_active": "true",
        })

        metadata.append({
            "sku": sku,
            "name": name,
            "category": category,
            "price": Decimal(price),
            "weight": weight,
            "season": season,
        })

    return rows, metadata

# GENERATE HISTORICAL SALES
def generate_sales(metadata):
    all_days = []
    current = START_DATE

    while current <= END_DATE:
        all_days.append(current)
        current += timedelta(days=1)

    date_weights = [
        (1.18 if day.weekday() >= 5 else 1.0)
        * (1.12 if day.month in (10, 11, 12) else 1.0)
        for day in all_days
    ]

    invoice_dates = sorted(
        rng.choices(all_days, weights=date_weights, k=INVOICE_COUNT)
    )

    first_names = [
        "Aarav", "Vivaan", "Aditya", "Vihaan",
        "Arjun", "Sai", "Anaya", "Diya",
        "Ira", "Aadhya", "Sara", "Riya",
        "Neha", "Meera", "Ishaan", "Kabir"
    ]

    last_names = [
        "Patil", "Shah", "Joshi", "Kulkarni",
        "Deshmukh", "More", "Nair", "Khan",
        "Pawar", "Jadhav", "Chavan", "Mane"
    ]

    rows = []
    line_distribution = Counter()

    for invoice_index, day in enumerate(invoice_dates, start=1):
        invoice_number = f"RTV2-{day:%y%m%d}-{invoice_index:06d}"

        customer = f"{rng.choice(first_names)} {rng.choice(last_names)}"

        hour = rng.choices(
            range(8, 22),
            weights=[1, 1, 2, 3, 4, 4, 4, 4, 5, 5, 4, 3, 2, 1]
        )[0]

        sale_time = datetime.combine(
            day,
            datetime.min.time()
        ).replace(
            hour=hour,
            minute=rng.randrange(60),
            second=rng.randrange(60)
        )

        line_count = rng.choices(
            [1, 2, 3, 4, 5],
            weights=[5, 28, 38, 22, 7]
        )[0]

        line_distribution[line_count] += 1

        available = metadata[:]
        selected = []

        for _ in range(line_count):
            weights = [
                product["weight"]
                * seasonal_factor(day, product["season"])
                * (
                    1.16
                    if day.weekday() >= 5
                    and product["category"] in (
                        "Snacks", "Beverages", "Bakery"
                    )
                    else 1.0
                )
                for product in available
            ]

            chosen = rng.choices(
                available,
                weights=weights,
                k=1
            )[0]

            selected.append(chosen)
            available.remove(chosen)

        invoice_lines = []
        invoice_total = Decimal("0.00")

        for product in selected:
            quantity = rng.choices(
                [1, 2, 3, 4, 5, 6],
                weights=[48, 25, 13, 7, 4, 3]
            )[0]

            promotion = rng.random() < (
                0.12 if day.month in (10, 11, 12) else 0.07
            )

            price_factor = rng.uniform(0.97, 1.04)

            if promotion:
                price_factor *= rng.uniform(0.88, 0.95)

            years_back = (END_DATE - day).days / 365.25

            price_factor *= max(
                0.88,
                1.0 - 0.025 * years_back
            )

            unit_price = (
                product["price"] * Decimal(str(price_factor))
            ).quantize(
                Decimal("0.01"),
                rounding=ROUND_HALF_UP
            )

            line_total = (
                unit_price * quantity
            ).quantize(Decimal("0.01"))

            invoice_total += line_total

            invoice_lines.append({
                "invoice_number": invoice_number,
                "sale_date": sale_time.strftime("%Y-%m-%d %H:%M:%S"),
                "customer_name": customer,
                "status": "COMPLETED",
                "sku": product["sku"],
                "product_name": product["name"],
                "quantity": quantity,
                "unit_price": money(unit_price),
                "line_total": money(line_total),
                "data_source": "SYNTHETIC_RETAIL_V2",
                "pattern": (
                    "PROMOTION" if promotion
                    else product["season"].upper()
                ),
                "promotion": str(promotion).lower(),
            })

        for line in invoice_lines:
            line["invoice_total"] = money(invoice_total)
            rows.append(line)

    return rows, invoice_dates, line_distribution



def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    supplier_rows = generate_suppliers()
    product_rows, metadata = generate_products()

    sales_rows, invoice_dates, line_distribution = generate_sales(metadata)

    write_csv("suppliers.csv", supplier_rows)
    write_csv("products.csv", product_rows)
    write_csv("historical_sales.csv", sales_rows)

    category_counts = dict(
        Counter(product["category"] for product in product_rows)
    )

    config = {
        "dataset_name": "Inventra Retail Dataset 2.0",
        "dataset_type": "synthetic_demo_data",
        "random_seed": SEED,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "organization_id_expected": 1,
        "period_start": START_DATE.isoformat(),
        "period_end": END_DATE.isoformat(),
        "target_invoices": INVOICE_COUNT,
        "actual_invoices": len(invoice_dates),
        "actual_sale_items": len(sales_rows),
        "products": len(product_rows),
        "suppliers": len(supplier_rows),
        "categories": category_counts,
        "invoice_line_distribution": dict(
            sorted(line_distribution.items())
        ),
        "inventory_policy": (
            "Current stock is independently generated. "
            "Historical sales must not alter inventory."
        ),
        "sales_policy": (
            "Synthetic completed transactions. "
            "Historical prices may differ from current prices."
        ),
        "files": [
            "products.csv",
            "suppliers.csv",
            "historical_sales.csv"
        ]
    }

    (OUTPUT_DIR / "dataset_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8"
    )
    print("INVENTRA RETAIL DATASET 2.0 GENERATED")
    print("Output:", OUTPUT_DIR)
    print("Products:", len(product_rows))
    print("Suppliers:", len(supplier_rows))
    print("Invoices:", f"{len(invoice_dates):,}")
    print("Sale items:", f"{len(sales_rows):,}")
    print("Period:", START_DATE, "to", END_DATE)

    print("\nCategory distribution:")

    for category, count in category_counts.items():
        print(f"{category}: {count}")

    print("\nDatabase modified: NO")


if __name__ == "__main__":
    main()