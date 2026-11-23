"""Focused tests for quality gating in inventory forecast orchestration."""
import pandas as pd

from services.inventory_forecast_orchestrator import _average_forecast_demand


def test_average_forecast_demand_uses_mean_of_valid_predictions():
    result = {"forecast": pd.DataFrame({"predicted_demand": [2.0, 4.0, 3.0]})}
    assert _average_forecast_demand(result) == 3.0


def test_average_forecast_demand_rejects_missing_forecast():
    assert _average_forecast_demand({"forecast": pd.DataFrame()}) is None


def test_average_forecast_demand_rejects_nan_prediction():
    result = {"forecast": pd.DataFrame({"predicted_demand": [2.0, float("nan")]})}
    assert _average_forecast_demand(result) is None


def test_average_forecast_demand_rejects_negative_prediction():
    result = {"forecast": pd.DataFrame({"predicted_demand": [2.0, -1.0]})}
    assert _average_forecast_demand(result) is None
