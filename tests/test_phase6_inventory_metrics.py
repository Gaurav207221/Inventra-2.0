from datetime import date

import pandas as pd
import pytest

from services.inventory_metrics_service import (
    calculate_safety_stock,
    calculate_sales_velocity,
    calculate_stockout_prediction,
)
from services.inventory_classification_service import classify_inventory
from services.inventory_seasonality_service import analyze_seasonality


def test_sales_velocity_reports_calendar_and_positive_day_rates():
    result = calculate_sales_velocity(60, 30, 10, history_quality="USABLE")
    assert result["sales_velocity_units_per_day"] == 2.0
    assert result["sales_velocity_units_per_positive_day"] == 6.0
    assert result["positive_sales_day_rate"] == pytest.approx(1 / 3, abs=0.0001)
    assert result["sales_velocity_status"] == "USABLE_RECORDED_RATE"


def test_sales_velocity_flags_stockout_censored_history():
    result = calculate_sales_velocity(
        60, 30, 10, stockout_event_count=1, history_quality="USABLE"
    )
    assert result["sales_velocity_status"] == "REVIEW_STOCKOUT_CONSTRAINED"


def test_statistical_safety_stock_uses_service_level_and_lead_time():
    result = calculate_safety_stock(2.0, 4, service_level=0.95)
    assert result["safety_stock_method"] == "STATISTICAL"
    assert result["safety_stock_quantity"] == pytest.approx(1.645 * 2 * 2, abs=0.01)


def test_safety_stock_uses_fixed_days_fallback_when_variability_missing():
    result = calculate_safety_stock(
        None, 5, fallback_daily_demand=2.0, fallback_safety_stock_days=3
    )
    assert result["safety_stock_quantity"] == 6.0
    assert result["safety_stock_method"] == "FIXED_DAYS_FALLBACK"


def test_invalid_service_level_is_rejected():
    with pytest.raises(ValueError, match="service_level"):
        calculate_safety_stock(1.0, 5, service_level=1.0)


def test_stockout_date_uses_ceiling_of_fractional_days():
    result = calculate_stockout_prediction(
        5, 2, reliable=True, as_of_date=date(2026, 1, 1)
    )
    assert result["estimated_days_until_stockout"] == 2.5
    assert result["predicted_stockout_date"] == "2026-01-04"


def test_stockout_date_is_withheld_for_unreliable_history():
    result = calculate_stockout_prediction(20, 2, reliable=False)
    assert result["predicted_stockout_date"] is None
    assert result["stockout_prediction_status"] == "MANUAL_REVIEW_HISTORY_QUALITY"


def test_zero_stock_is_reported_as_stockout_now_even_without_forecast():
    result = calculate_stockout_prediction(0, None, reliable=False, as_of_date=date(2026, 1, 1))
    assert result["predicted_stockout_date"] == "2026-01-01"
    assert result["stockout_prediction_status"] == "STOCKOUT_NOW"


def test_dead_stock_is_only_a_candidate_and_requires_review():
    result = classify_inventory(
        current_stock=20,
        maximum_stock=100,
        days_of_cover=None,
        history_quality="INSUFFICIENT",
        positive_sales_days=0,
        observation_days=120,
        stockout_event_count=0,
        dead_stock_observation_days=90,
    )
    assert result["inventory_classification"] == "DEAD_STOCK_CANDIDATE"
    assert result["is_dead_stock_candidate"] is True
    assert result["classification_review_required"] is True


def test_stockout_event_prevents_dead_stock_classification():
    result = classify_inventory(
        current_stock=20,
        maximum_stock=100,
        days_of_cover=None,
        history_quality="LOW",
        positive_sales_days=0,
        observation_days=120,
        stockout_event_count=1,
    )
    assert result["is_dead_stock_candidate"] is False
    assert result["inventory_classification"] == "REVIEW"


def test_overstock_uses_configured_maximum_without_demand_forecast():
    result = classify_inventory(
        current_stock=120,
        maximum_stock=100,
        days_of_cover=None,
        history_quality="INSUFFICIENT",
        positive_sales_days=0,
        observation_days=30,
    )
    assert result["is_overstocked"] is True
    assert result["inventory_classification"] == "OVERSTOCKED"


def test_slow_moving_requires_reliable_sales_history_and_high_cover():
    result = classify_inventory(
        current_stock=200,
        maximum_stock=500,
        days_of_cover=120,
        history_quality="USABLE",
        positive_sales_days=30,
        observation_days=180,
    )
    assert result["inventory_classification"] == "SLOW_MOVING"
    assert result["is_slow_moving"] is True


def test_weekly_seasonality_is_available_after_eight_weeks():
    dates = pd.date_range("2026-01-01", periods=70, freq="D")
    sales = pd.DataFrame({"date": dates, "quantity": [5 if d.dayofweek == 0 else 1 for d in dates]})
    result = analyze_seasonality(sales, history_quality="USABLE")
    assert result["weekly_status"] == "AVAILABLE"
    assert result["weekly_pattern"]["highest_average_weekday"] == "Monday"
    assert result["monthly_status"] == "INSUFFICIENT_HISTORY"


def test_monthly_seasonality_requires_two_years_of_history():
    dates = pd.date_range("2024-01-01", periods=800, freq="D")
    sales = pd.DataFrame({"date": dates, "quantity": [float(d.month) for d in dates]})
    result = analyze_seasonality(sales, history_quality="USABLE")
    assert result["monthly_status"] == "AVAILABLE"
    assert result["monthly_pattern"]["average_units_by_month"]["December"] == 12.0


def test_overstock_can_be_detected_from_reliable_demand_coverage():
    result = classify_inventory(
        current_stock=200,
        maximum_stock=500,
        days_of_cover=220,
        history_quality="USABLE",
        positive_sales_days=30,
        observation_days=180,
    )
    assert result["is_overstocked"] is True
    assert result["inventory_classification"] == "OVERSTOCKED"
