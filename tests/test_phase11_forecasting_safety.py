"""Additional Phase 11 demand-forecasting regression tests.

These complement tests/test_forecasting_service.py. They do not modify
inventory transaction-safety tests or production code.
"""
import numpy as np
import pandas as pd

from services.forecasting_service import (
    _calculate_metrics,
    _clean_series,
    compare_forecasting_models,
    forecast_demand,
)


def test_duplicate_dates_are_aggregated_before_forecasting():
    sales = pd.DataFrame(
        {
            "date": ["2026-01-01", "2026-01-01", "2026-01-03"],
            "quantity": [2, 3, 4],
        }
    )

    cleaned = _clean_series(sales)

    assert list(cleaned["quantity"]) == [5.0, 0.0, 4.0]
    assert len(cleaned) == 3


def test_invalid_date_withholds_forecast_for_manual_review():
    sales = pd.DataFrame(
        {
            "date": ["2026-01-01", "not-a-date", "2026-01-03"],
            "quantity": [2, 3, 4],
        }
    )

    result = forecast_demand(sales, horizon=7)

    assert result["status"] == "invalid_history"
    assert result["manual_review_required"] is True
    assert result["forecast"].empty
    assert result["metrics"] is None
    assert result["invalid_observation_count"] == 1


def test_negative_quantity_is_clipped_and_does_not_create_negative_demand():
    sales = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=40, freq="D"),
            "quantity": [-5.0] + [1.0] * 39,
        }
    )

    cleaned = _clean_series(sales)

    assert (cleaned["quantity"] >= 0).all()
    assert cleaned.loc[0, "quantity"] == 0.0


def test_forecast_dates_begin_after_last_history_date():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    sales = pd.DataFrame({"date": dates, "quantity": [2.0] * len(dates)})

    result = forecast_demand(sales, horizon=5)

    assert len(result["forecast"]) == 5
    forecast_dates = pd.to_datetime(result["forecast"]["date"])
    assert forecast_dates.iloc[0] == dates[-1] + pd.Timedelta(days=1)
    assert forecast_dates.iloc[-1] == dates[-1] + pd.Timedelta(days=5)


def test_forecast_predictions_are_finite_and_non_negative_for_sparse_history():
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    quantities = np.zeros(90)
    quantities[[10, 50, 80]] = [2.0, 4.0, 3.0]
    sales = pd.DataFrame({"date": dates, "quantity": quantities})

    result = forecast_demand(sales, horizon=14)
    predictions = result["forecast"]["predicted_demand"].to_numpy(dtype=float)

    assert result["status"] == "intermittent_baseline"
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_metrics_return_none_for_empty_or_mismatched_inputs():
    expected = {"mae": None, "rmse": None, "mape": None, "wape": None}
    assert _calculate_metrics([], []) == expected
    assert _calculate_metrics([1.0, 2.0], [1.0]) == expected


def test_model_comparison_fails_closed_on_invalid_history():
    sales = pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=50, freq="D").astype(str),
            "quantity": [1.0] * 50,
        }
    )
    sales.loc[10, "quantity"] = np.inf

    comparison = compare_forecasting_models(sales)

    assert comparison.empty
    assert list(comparison.columns) == ["model", "mae", "rmse", "mape", "wape"]
