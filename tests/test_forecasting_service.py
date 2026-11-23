import numpy as np
import pandas as pd
import pytest

from services.forecasting_service import forecast_demand, compare_forecasting_models


def test_empty_history_is_not_a_forecast():
    result = forecast_demand(pd.DataFrame(columns=["date", "quantity"]), horizon=14)
    assert result["status"] == "no_data"
    assert result["metrics"] is None
    assert result["forecast"].empty


def test_zero_history_is_flagged():
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    sales = pd.DataFrame({"date": dates, "quantity": 0.0})
    result = forecast_demand(sales, horizon=14)
    assert result["status"] == "zero_history"
    assert result["quality_status"] == "Unavailable"
    assert (result["forecast"]["predicted_demand"] == 0).all()


def test_sparse_history_uses_labeled_intermittent_baseline():
    dates = pd.date_range("2026-01-01", periods=180, freq="D")
    quantities = np.zeros(180)
    quantities[[20, 80, 150]] = [3, 4, 2]
    sales = pd.DataFrame({"date": dates, "quantity": quantities})
    result = forecast_demand(sales, horizon=30)
    assert result["status"] == "intermittent_baseline"
    assert result["quality_status"] == "Low Confidence"
    assert result["forecast"]["predicted_demand"].mean() > 0

def test_intermittent_baseline_calculates_all_metrics_with_positive_holdout():
    dates = pd.date_range("2026-01-01", periods=180, freq="D")
    quantities = np.zeros(180)

    # Training-period demand
    quantities[[20, 80, 120]] = [3, 4, 2]

    # Positive demand in the final 28-day evaluation window
    quantities[[160, 170]] = [5, 2]

    sales = pd.DataFrame({
        "date": dates,
        "quantity": quantities,
    })

    result = forecast_demand(sales, horizon=30)
    metrics = result["metrics"]

    assert result["status"] == "intermittent_baseline"
    assert metrics is not None

    assert metrics["mae"] is not None
    assert metrics["rmse"] is not None
    assert metrics["mape"] is not None
    assert metrics["wape"] is not None

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0
    assert metrics["mape"] >= 0
    assert metrics["wape"] >= 0


def test_intermittent_baseline_handles_zero_positive_holdout():
    dates = pd.date_range("2026-01-01", periods=180, freq="D")
    quantities = np.zeros(180)

    # All positive demand occurs before the evaluation window
    quantities[[20, 80, 120]] = [3, 4, 2]

    sales = pd.DataFrame({
        "date": dates,
        "quantity": quantities,
    })

    result = forecast_demand(sales, horizon=30)
    metrics = result["metrics"]

    assert result["status"] == "intermittent_baseline"
    assert metrics is not None

    assert metrics["mae"] is not None
    assert metrics["rmse"] is not None

    # Undefined because the evaluation window has no positive actual demand
    assert metrics["mape"] is None
    assert metrics["wape"] is None

    assert metrics["mae"] >= 0
    assert metrics["rmse"] >= 0

def test_dense_history_returns_finite_forecast():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-01-01", periods=180, freq="D")
    quantities = np.maximum(
        0,
        5 + 1.5 * np.sin(np.arange(180) * 2 * np.pi / 7) + rng.normal(0, 0.8, 180),
    )
    sales = pd.DataFrame({"date": dates, "quantity": quantities})
    result = forecast_demand(sales, horizon=30)
    assert len(result["forecast"]) == 30
    assert np.isfinite(result["forecast"]["predicted_demand"]).all()
    assert (result["forecast"]["predicted_demand"] >= 0).all()
    assert result["model_name"]


@pytest.mark.parametrize("horizon", [0, -1, 91, 1.5])
def test_invalid_horizon_is_rejected(horizon):
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    sales = pd.DataFrame({"date": dates, "quantity": 1.0})
    with pytest.raises(ValueError):
        forecast_demand(sales, horizon=horizon)


def test_missing_columns_are_rejected():
    with pytest.raises(ValueError):
        forecast_demand(pd.DataFrame({"day": ["2026-01-01"], "sales": [2]}), 7)

@pytest.mark.parametrize("bad_quantity", [np.inf, -np.inf])
def test_infinite_sales_quantities_are_excluded(bad_quantity):
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    quantities = np.ones(40, dtype=float)
    quantities[5] = bad_quantity
    sales = pd.DataFrame({"date": dates, "quantity": quantities})

    from services.forecasting_service import _clean_series
    cleaned = _clean_series(sales)

    assert np.isfinite(cleaned["quantity"]).all()
    assert (cleaned["quantity"] >= 0).all()
    assert len(cleaned) == 40


def test_non_numeric_sales_quantity_is_excluded_without_breaking_history():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    quantities = [1.0] * 40
    quantities[5] = "not-a-number"

    sales = pd.DataFrame({
        "date": dates,
        "quantity": quantities,
    })

    from services.forecasting_service import _clean_series
    cleaned = _clean_series(sales)

    assert len(cleaned) == 40
    assert np.isfinite(cleaned["quantity"]).all()
    assert (cleaned["quantity"] >= 0).all()

    # The calendar remains continuous, including the invalid observation's date.
    invalid_date = pd.Timestamp("2026-01-06")
    row = cleaned.loc[cleaned["date"] == invalid_date]

    assert len(row) == 1
    assert row.iloc[0]["quantity"] == 0.0


@pytest.mark.parametrize(
    "actual,predicted",
    [
        ([1.0, np.inf], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, np.nan]),
        ([1.0, -1.0], [1.0, 2.0]),
        ([1.0, 2.0], [1.0, -2.0]),
    ],
)
def test_invalid_values_do_not_produce_forecast_metrics(actual, predicted):
    from services.forecasting_service import _calculate_metrics

    metrics = _calculate_metrics(actual, predicted)

    assert metrics == {"mae": None, "rmse": None, "mape": None, "wape": None}

def test_model_selection_prefers_baseline_when_ml_does_not_improve(
    monkeypatch,
):
    from services import forecasting_service as fs

    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    sales = pd.DataFrame({
        "date": dates,
        "quantity": np.tile([5, 6, 7, 6, 5, 4, 5], 13)[:90],
    })

    def fake_evaluate(history, model_name, test_days):
        scores = {
            "7-Day Moving Average": (10.0, 1.0),
            "Seasonal Naive (7-day)": (12.0, 1.2),
            "Historical Mean": (13.0, 1.3),
            "Same Weekday Mean": (11.0, 1.1),
            "Gradient Boosting": (10.0, 1.0),
            "Random Forest": (10.5, 1.05),
        }
        wape, mae = scores[model_name]
        return {"metrics": {"wape": wape, "mae": mae}}

    monkeypatch.setattr(fs, "_walk_forward_evaluate", fake_evaluate)
    monkeypatch.setattr(
        fs,
        "_forecast_future",
        lambda history, model_name, horizon: pd.DataFrame({
            "date": pd.date_range(
                history["date"].max() + pd.Timedelta(days=1),
                periods=horizon,
            ),
            "predicted_demand": [5.0] * horizon,
        }),
    )

    result = fs.forecast_demand(sales, horizon=7)

    assert result["model_name"] == "7-Day Moving Average"