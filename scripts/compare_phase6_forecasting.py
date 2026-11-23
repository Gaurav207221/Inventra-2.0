import importlib.util
import time
from pathlib import Path

import pandas as pd
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from database.connection import SessionLocal

# Register all SQLAlchemy models before querying.
import models.supplier
import models.product
import models.inventory
import models.sales

from services.forecasting_service import (
    get_products_for_forecasting,
    get_daily_sales,
    forecast_demand as optimized_forecast,
)


BACKUP = ROOT / "services" / "forecasting_service_before_optimization.py"

spec = importlib.util.spec_from_file_location(
    "original_forecasting_service", BACKUP
)
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)

def main():
    session = SessionLocal()
    results = []

    try:
        products = get_products_for_forecasting(session)
        print(f"Products found: {len(products)}")

        for product in products:
            sales = get_daily_sales(session, product.id)

            if sales.empty:
                continue

            print(f"Comparing: {product.name} ({product.sku})")

            start = time.perf_counter()
            old = original.forecast_demand(sales.copy(), horizon=30)
            old_time = time.perf_counter() - start

            start = time.perf_counter()
            new = optimized_forecast(sales.copy(), horizon=30)
            new_time = time.perf_counter() - start

            old_metrics = old.get("metrics") or {}
            new_metrics = new.get("metrics") or {}

            old_forecast = old.get("forecast")
            new_forecast = new.get("forecast")

            old_demand = (
                float(old_forecast["predicted_demand"].sum())
                if old_forecast is not None and not old_forecast.empty
                else None
            )

            new_demand = (
                float(new_forecast["predicted_demand"].sum())
                if new_forecast is not None and not new_forecast.empty
                else None
            )

            results.append({
                "product": product.name,
                "sku": product.sku,
                "old_status": old.get("status"),
                "new_status": new.get("status"),
                "old_model": old.get("model_name"),
                "new_model": new.get("model_name"),
                "old_wape": old_metrics.get("wape"),
                "new_wape": new_metrics.get("wape"),
                "old_mae": old_metrics.get("mae"),
                "new_mae": new_metrics.get("mae"),
                "old_30d_demand": old_demand,
                "new_30d_demand": new_demand,
                "old_seconds": round(old_time, 3),
                "new_seconds": round(new_time, 3),
            })

        df = pd.DataFrame(results)

        output = ROOT / "data" / "phase6_forecasting_comparison.csv"
        df.to_csv(output, index=False)

        print("\n========== COMPARISON SUMMARY ==========")
        print(df.to_string(index=False))
        print(f"\nResults saved to: {output}")

        comparable = df.dropna(subset=["old_wape", "new_wape"])

        if not comparable.empty:
            print("\nAverage WAPE:")
            print("Original:", round(comparable["old_wape"].mean(), 2))
            print("Optimized:", round(comparable["new_wape"].mean(), 2))

            print("\nAverage MAE:")
            print("Original:", round(comparable["old_mae"].mean(), 2))
            print("Optimized:", round(comparable["new_mae"].mean(), 2))

        print("\nProducts compared:", len(df))

    finally:
        session.close()


if __name__ == "__main__":
    main()