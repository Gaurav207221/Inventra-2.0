"""Deterministic inventory metrics for Phase 6 Advanced Inventory Intelligence.
All functions are pure calculations. They do not access or mutate the database.
"""
from __future__ import annotations
from datetime import date, timedelta
from math import ceil, isfinite, sqrt
from statistics import NormalDist
from typing import Any


def _finite_nonnegative(value: Any, *, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number.") from exc
    if not isfinite(number) or number < 0:
        raise ValueError(f"{name} must be a finite non-negative number.")
    return number


def calculate_sales_velocity(
    total_units_sold: Any,
    calendar_days: int,
    positive_sales_days: int,
    *,
    stockout_event_count: int = 0,
    history_quality: str = "UNKNOWN",
) -> dict[str, Any]:
    """Return recorded-sales velocity and an explicit reliability label.
    Calendar-day velocity is a recorded-sales rate, not proof of unconstrained
    customer demand. A stockout event or weak history forces review status.
    """
    units = _finite_nonnegative(total_units_sold, name="total_units_sold")
    if not isinstance(calendar_days, int) or calendar_days < 1:
        raise ValueError("calendar_days must be a positive integer.")
    if not isinstance(positive_sales_days, int) or not 0 <= positive_sales_days <= calendar_days:
        raise ValueError("positive_sales_days must be between zero and calendar_days.")
    if not isinstance(stockout_event_count, int) or stockout_event_count < 0:
        raise ValueError("stockout_event_count must be a non-negative integer.")

    per_calendar_day = units / calendar_days
    per_positive_day = units / positive_sales_days if positive_sales_days else 0.0
    rate = positive_sales_days / calendar_days
    quality = str(history_quality).upper()
    if stockout_event_count:
        status = "REVIEW_STOCKOUT_CONSTRAINED"
    elif quality == "USABLE":
        status = "USABLE_RECORDED_RATE"
    else:
        status = "REVIEW_HISTORY_QUALITY"

    return {
        "sales_velocity_units_per_day": round(per_calendar_day, 4),
        "sales_velocity_units_per_positive_day": round(per_positive_day, 4),
        "positive_sales_day_rate": round(rate, 4),
        "sales_velocity_status": status,
    }


def calculate_safety_stock(
    daily_demand_std: Any | None,
    lead_time_days: int,
    *,
    service_level: float = 0.95,
    fallback_daily_demand: Any = 0.0,
    fallback_safety_stock_days: int = 3,
) -> dict[str, Any]:
    """Calculate safety stock using Z * sigma_daily * sqrt(lead time).
    If demand variability is unavailable, use the configured fixed-days fallback.
    """
    if not isinstance(lead_time_days, int) or lead_time_days < 0:
        raise ValueError("lead_time_days must be a non-negative integer.")
    if not isinstance(fallback_safety_stock_days, int) or fallback_safety_stock_days < 0:
        raise ValueError("fallback_safety_stock_days must be a non-negative integer.")
    try:
        service_level = float(service_level)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("service_level must be between 0.50 and 0.999.") from exc
    if not isfinite(service_level) or not 0.50 <= service_level <= 0.999:
        raise ValueError("service_level must be between 0.50 and 0.999.")

    z_score = NormalDist().inv_cdf(service_level)
    if daily_demand_std is not None:
        try:
            sigma = _finite_nonnegative(daily_demand_std, name="daily_demand_std")
        except ValueError:
            sigma = None
        if sigma is not None:
            quantity = z_score * sigma * sqrt(lead_time_days)
            return {
                "safety_stock_quantity": round(quantity, 3),
                "safety_stock_method": "STATISTICAL",
                "service_level": service_level,
                "service_level_z_score": round(z_score, 4),
            }

    daily = _finite_nonnegative(fallback_daily_demand, name="fallback_daily_demand")
    return {
        "safety_stock_quantity": round(daily * fallback_safety_stock_days, 3),
        "safety_stock_method": "FIXED_DAYS_FALLBACK",
        "service_level": service_level,
        "service_level_z_score": round(z_score, 4),
    }


def calculate_stockout_prediction(
    current_stock: Any,
    forecast_daily_demand: Any | None,
    *,
    reliable: bool,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Estimate stockout date from current on-hand stock, excluding unknown PO ETAs."""
    stock = _finite_nonnegative(current_stock, name="current_stock")
    today = as_of_date or date.today()
    if stock <= 0:
        return {
            "estimated_days_until_stockout": 0.0,
            "predicted_stockout_date": today.isoformat(),
            "stockout_prediction_status": "STOCKOUT_NOW",
        }
    if not reliable:
        return {
            "estimated_days_until_stockout": None,
            "predicted_stockout_date": None,
            "stockout_prediction_status": "MANUAL_REVIEW_HISTORY_QUALITY",
        }
    try:
        demand = _finite_nonnegative(forecast_daily_demand, name="forecast_daily_demand")
    except ValueError:
        demand = 0.0
    if demand <= 0:
        return {
            "estimated_days_until_stockout": None,
            "predicted_stockout_date": None,
            "stockout_prediction_status": "NO_POSITIVE_FORECAST_DEMAND",
        }
    days = stock / demand
    predicted_date = today + timedelta(days=max(1, ceil(days)))
    return {
        "estimated_days_until_stockout": round(days, 2),
        "predicted_stockout_date": predicted_date.isoformat(),
        "stockout_prediction_status": "ESTIMATE_FROM_CURRENT_STOCK",
    }
