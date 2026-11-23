from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd

from services.inventory_intelligence_service import (
    _forecast_product_worker,
)


def create_benchmark_data(product_count=12):
    datasets = {}

    dates = pd.date_range(
        end=pd.Timestamp.today().normalize(),
        periods=180,
        freq="D",
    )

    for product_id in range(1, product_count + 1):
        rng = np.random.default_rng(product_id)

        quantities = np.maximum(
            0,
            8
            + 2 * np.sin(np.arange(180) * 2 * np.pi / 7)
            + rng.normal(0, 1, 180),
        )

        datasets[product_id] = pd.DataFrame({
            "date": dates,
            "quantity": quantities,
        })

    return datasets


def run_sequential(datasets, horizon):
    return {
        product_id: _forecast_product_worker(sales, horizon)
        for product_id, sales in datasets.items()
    }


def run_parallel(datasets, horizon, workers):
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            product_id: executor.submit(
                _forecast_product_worker,
                sales,
                horizon,
            )
            for product_id, sales in datasets.items()
        }

        return {
            product_id: future.result()
            for product_id, future in futures.items()
        }


def main():
    datasets = create_benchmark_data(product_count=12)
    horizon = 14

    timings = {}
    results = {}

    start = perf_counter()
    results["Sequential"] = run_sequential(datasets, horizon)
    timings["Sequential"] = perf_counter() - start

    for workers in (2, 4):
        start = perf_counter()
        results[f"{workers} Workers"] = run_parallel(
            datasets,
            horizon,
            workers,
        )
        timings[f"{workers} Workers"] = perf_counter() - start

    # Verify equivalent predictions.
    baseline = results["Sequential"]

    for method, method_results in results.items():
        for product_id in datasets:
            expected = baseline[product_id]["forecast"]
            actual = method_results[product_id]["forecast"]

            pd.testing.assert_frame_equal(
                expected.reset_index(drop=True),
                actual.reset_index(drop=True),
                check_exact=False,
                rtol=1e-9,
                atol=1e-9,
            )

    print("\nFORECASTING PERFORMANCE BENCHMARK")
    print("-" * 45)

    for method, elapsed in timings.items():
        print(f"{method:15} : {elapsed:.2f} seconds")

    sequential_time = timings["Sequential"]

    print("\nSPEEDUP")
    for method, elapsed in timings.items():
        print(f"{method:15} : {sequential_time / elapsed:.2f}x")

    print("\nAll forecast results are equivalent.")


if __name__ == "__main__":
    main()