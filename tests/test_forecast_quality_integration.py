"""Regression tests for invalid-history safeguards in forecasting."""
import numpy as np
import pandas as pd

from services.forecasting_service import _clean_series, forecast_demand, compare_forecasting_models


def test_clean_series_preserves_calendar_and_tracks_invalid_quantity():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    quantities = [1.0] * 40
    quantities[5] = "not-a-number"
    cleaned = _clean_series(pd.DataFrame({"date": dates, "quantity": quantities}))

    assert len(cleaned) == 40
    assert np.isfinite(cleaned["quantity"]).all()
    assert cleaned.attrs["invalid_observation_count"] == 1
    assert cleaned.attrs["invalid_observation_dates"] == ["2026-01-06T00:00:00"]


def test_forecast_is_withheld_when_quantity_is_invalid():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    quantities = [2.0] * 60
    quantities[10] = "not-a-number"
    result = forecast_demand(pd.DataFrame({"date": dates, "quantity": quantities}), horizon=7)

    assert result["status"] == "invalid_history"
    assert result["forecast"].empty
    assert result["quality_status"] == "Unavailable"
    assert result["quality_level"] == "red"
    assert result["manual_review_required"] is True
    assert result["invalid_observation_count"] == 1


def test_forecast_is_withheld_when_quantity_is_infinite():
    dates = pd.date_range("2026-01-01", periods=40, freq="D")
    quantities = [1.0] * 40
    quantities[3] = np.inf
    result = forecast_demand(pd.DataFrame({"date": dates, "quantity": quantities}), horizon=7)

    assert result["status"] == "invalid_history"
    assert result["forecast"].empty
    assert result["invalid_observation_count"] == 1


def test_forecast_is_withheld_when_date_is_invalid():
    sales = pd.DataFrame({"date": ["not-a-date", "2026-01-02"], "quantity": [3, 2]})
    result = forecast_demand(sales, horizon=7)

    assert result["status"] == "invalid_history"
    assert result["forecast"].empty
    assert result["invalid_observation_count"] == 1


def test_model_comparison_returns_no_scores_for_invalid_history():
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    quantities = [2.0] * 60
    quantities[5] = "not-a-number"
    result = compare_forecasting_models(pd.DataFrame({"date": dates, "quantity": quantities}))

    assert result.empty


def test_clean_series_accepts_mixed_date_formats_without_inference_warning():
    import warnings

    sales = pd.DataFrame({
        "date": ["2026-01-01", "2026/01/02", pd.Timestamp("2026-01-03")],
        "quantity": [1, 2, 3],
    })
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        cleaned = _clean_series(sales)

    assert len(cleaned) == 3
    assert cleaned["quantity"].tolist() == [1.0, 2.0, 3.0]
    assert cleaned.attrs["invalid_observation_count"] == 0
def test_forecast_uses_requested_lookback_window(monkeypatch):
    from datetime import date, timedelta
    from unittest.mock import Mock

    import services.forecast_quality_integration as integration

    expected_start_date = date.today() - timedelta(days=89)
    fake_sales = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=3, freq="D"),
        "quantity": [1.0, 2.0, 1.0],
    })

    mock_get_sales = Mock(return_value=fake_sales)
    mock_quality = Mock()
    mock_quality.to_dict.return_value = {}
    mock_quality.quality_level = "HIGH"
    mock_quality.warnings = []
    mock_quality.forecast_recommendation = "Suitable for forecasting"

    monkeypatch.setattr(integration, "get_daily_sales", mock_get_sales)
    monkeypatch.setattr(
        integration,
        "assess_sales_history_quality",
        Mock(return_value=mock_quality),
    )
    monkeypatch.setattr(
        integration,
        "forecast_demand",
        Mock(return_value={
            "forecast": pd.DataFrame(),
            "quality_status": "Available",
            "quality_level": "green",
        }),
    )

    integration.forecast_product_with_quality(
        session=Mock(),
        product_id=1,
        horizon_days=7,
        lookback_days=90,
    )

    mock_get_sales.assert_called_once_with(
        session=mock_get_sales.call_args.kwargs["session"],
        product_id=1,
        start_date=expected_start_date,
    )
