from pathlib import Path

import numpy as np
import pandas as pd

from database.connection import SessionLocal
from services.forecasting_service import get_products_for_forecasting


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_FILE = DATA_DIR / "demo_sales.csv"


def generate_demo_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    with SessionLocal() as session:
        products = get_products_for_forecasting(session)

        product_data = [
            {
                "product_id": product.id,
                "product_name": product.name,
                "sku": product.sku,
            }
            for product in products
        ]

    if not product_data:
        raise RuntimeError(
            "No active products found. Create a product first."
        )

    # Generate 180 days ending yesterday.
    dates = pd.date_range(
        end=pd.Timestamp.today().normalize() - pd.Timedelta(days=1),
        periods=180,
        freq="D",
    )

    rows = []

    for product in product_data:
        product_id = product["product_id"]

        # Different demand levels for different products.
        base_demand = int(rng.integers(3, 15))
        weekly_pattern = [0.75, 0.90, 1.00, 1.10, 1.30, 1.50, 1.20]
        trend = rng.uniform(-0.005, 0.012)

        for day_number, current_date in enumerate(dates):
            weekday_factor = weekly_pattern[current_date.dayofweek]
            trend_factor = max(
                0.5,
                1 + trend * day_number,
            )

            # Occasional promotions create realistic demand spikes.
            promotion_factor = (
                1.8 if rng.random() < 0.06 else 1.0
            )

            expected_demand = (
                base_demand
                * weekday_factor
                * trend_factor
                * promotion_factor
            )

            quantity = int(
                rng.poisson(max(expected_demand, 0.1))
            )

            rows.append(
                {
                    "date": current_date.date().isoformat(),
                    "product_id": product_id,
                    "product_name": product["product_name"],
                    "sku": product["sku"],
                    "quantity": quantity,
                    "data_source": "SYNTHETIC_DEMO",
                }
            )

    dataset = pd.DataFrame(rows)
    dataset.to_csv(OUTPUT_FILE, index=False)

    print("Demo dataset created successfully.")
    print(f"File: {OUTPUT_FILE}")
    print(f"Rows: {len(dataset)}")
    print(f"Products: {dataset['product_id'].nunique()}")
    print(f"Date range: {dataset['date'].min()} to {dataset['date'].max()}")
    print("\nSample:")
    print(dataset.head(10).to_string(index=False))


if __name__ == "__main__":
    generate_demo_dataset()