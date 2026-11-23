"""Phase 11 integration validation for quality-aware inventory forecasting."""
from types import SimpleNamespace

import pandas as pd

import services.inventory_forecast_orchestrator as orchestrator
from services.inventory_forecast_orchestrator import _average_forecast_demand


def _forecast_result(
    *,
    product_id=1,
    quality="USABLE",
    status="baseline",
    values=(2.0, 4.0, 3.0),
    message=None,
):
    forecast = None if values is None else pd.DataFrame({"predicted_demand": list(values)})
    return {
        "product_id": product_id,
        "product_name": "Test Product",
        "sku": "TEST-001",
        "history_quality_level": quality,
        "status": status,
        "forecast": forecast,
        "message": message,
        "history_quality_warnings": [],
        "history_quality_recommendation": "Review history" if quality != "USABLE" else None,
        "operational_quality_status": "Good",
    }


def _run_with_mocked_services(monkeypatch, forecast_results):
    captured = {}
    recommendation = SimpleNamespace(product_id=1, suggested_order_quantity=5)

    def fake_forecasts(**kwargs):
        captured["forecast_kwargs"] = kwargs
        return forecast_results

    def fake_analyze_inventory(**kwargs):
        captured["inventory_kwargs"] = kwargs
        return [recommendation]

    monkeypatch.setattr(orchestrator, "forecast_all_products_with_quality", fake_forecasts)
    monkeypatch.setattr(orchestrator, "analyze_inventory", fake_analyze_inventory)

    result = orchestrator.analyze_inventory_with_forecasts(session=object())
    return result, captured, recommendation


def test_average_forecast_demand_accepts_only_finite_nonnegative_values():
    assert _average_forecast_demand(
        {"forecast": pd.DataFrame({"predicted_demand": [2.0, 4.0, 3.0]})}
    ) == 3.0
    assert _average_forecast_demand({"forecast": pd.DataFrame()}) is None
    assert _average_forecast_demand(
        {"forecast": pd.DataFrame({"predicted_demand": [1.0, float("nan")]})}
    ) is None
    assert _average_forecast_demand(
        {"forecast": pd.DataFrame({"predicted_demand": [1.0, -0.1]})}
    ) is None


def test_usable_history_and_valid_status_feed_demand_into_inventory_analysis(monkeypatch):
    result, captured, _ = _run_with_mocked_services(
        monkeypatch, [_forecast_result(values=(2.0, 4.0, 3.0))]
    )

    assert captured["inventory_kwargs"]["demand_by_product"] == {1: 3.0}
    assert result["trusted_forecast_count"] == 1
    assert result["forecast_quality_by_product"][1]["forecast_used_for_inventory"] is True
    assert result["read_only"] is True


def test_low_quality_history_is_not_used_for_demand_based_ordering(monkeypatch):
    result, captured, _ = _run_with_mocked_services(
        monkeypatch, [_forecast_result(quality="LOW", values=(2.0, 4.0, 3.0))]
    )

    assert captured["inventory_kwargs"]["demand_by_product"] == {}
    assert result["trusted_forecast_count"] == 0
    assert result["forecast_quality_by_product"][1]["forecast_used_for_inventory"] is False
    assert "minimum-stock" in result["note"].lower()


def test_invalid_predictions_are_not_used_for_ordering(monkeypatch):
    result, captured, _ = _run_with_mocked_services(
        monkeypatch, [_forecast_result(values=(2.0, float("nan"), 3.0))]
    )

    assert captured["inventory_kwargs"]["demand_by_product"] == {}
    assert result["forecast_quality_by_product"][1]["average_forecast_daily_demand"] is None
    assert result["forecast_quality_by_product"][1]["forecast_used_for_inventory"] is False


def test_forecast_error_is_reported_without_stopping_inventory_analysis(monkeypatch):
    result, captured, _ = _run_with_mocked_services(
        monkeypatch,
        [_forecast_result(quality="INSUFFICIENT", status="error", values=None, message="model unavailable")],
    )

    assert captured["inventory_kwargs"]["demand_by_product"] == {}
    assert result["forecast_quality_by_product"][1]["forecast_error"] == "model unavailable"
    assert result["recommendations"]
    assert result["trusted_forecast_count"] == 0
