"""Weekly and annual recurring seasonality analysis for daily sales history."""
from __future__ import annotations
from typing import Any
import pandas as pd


def analyze_seasonality(
    daily_sales: pd.DataFrame | None,
    *,
    history_quality: str = "UNKNOWN",
    stockout_event_count: int = 0,
    minimum_weekly_days: int = 56,
    minimum_annual_days: int = 730,
) -> dict[str, Any]:
    """Analyze weekday patterns and month-of-year patterns when history permits.

    Annual recurring seasonality is withheld unless at least two years of daily
    history are available. Zero-recorded-sales days remain observations, not
    confirmed zero demand.
    """
    empty = {
        "weekly_status": "INSUFFICIENT_HISTORY",
        "weekly_pattern": {},
        "monthly_status": "INSUFFICIENT_HISTORY",
        "monthly_pattern": {},
        "seasonality_warnings": [],
    }
    if daily_sales is None or not isinstance(daily_sales, pd.DataFrame) or daily_sales.empty:
        empty["seasonality_warnings"].append("No daily sales history is available for seasonality analysis.")
        return empty
    if not {"date", "quantity"}.issubset(daily_sales.columns):
        raise ValueError("daily_sales must contain date and quantity columns.")

    data = daily_sales[["date", "quantity"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["quantity"] = pd.to_numeric(data["quantity"], errors="coerce")
    data = data.dropna(subset=["date", "quantity"])
    data = data[data["quantity"] >= 0].sort_values("date")
    if data.empty:
        empty["seasonality_warnings"].append("No valid non-negative daily sales observations are available.")
        return empty

    span_days = int((data["date"].max().normalize() - data["date"].min().normalize()).days) + 1
    quality = str(history_quality).upper()
    constrained = stockout_event_count > 0 or quality != "USABLE"
    warnings: list[str] = []
    if constrained:
        warnings.append("Seasonal patterns are exploratory only because history quality is not USABLE or stockout events were recorded.")

    result = dict(empty)
    if span_days >= minimum_weekly_days:
        data["weekday"] = data["date"].dt.day_name()
        weekday_means = data.groupby(data["date"].dt.dayofweek)["quantity"].mean()
        labels = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        pattern = {labels[int(day)]: round(float(value), 3) for day, value in weekday_means.items()}
        if len(weekday_means):
            peak = int(weekday_means.idxmax())
            trough = int(weekday_means.idxmin())
            result["weekly_pattern"] = {
                "average_units_by_weekday": pattern,
                "highest_average_weekday": labels[peak],
                "lowest_average_weekday": labels[trough],
            }
            result["weekly_status"] = "EXPLORATORY_REVIEW" if constrained else "AVAILABLE"
    else:
        warnings.append(f"Weekly seasonality requires at least {minimum_weekly_days} calendar days of history.")

    distinct_months = data["date"].dt.to_period("M").nunique()
    if span_days >= minimum_annual_days and distinct_months >= 24:
        data["month_number"] = data["date"].dt.month
        month_means = data.groupby("month_number")["quantity"].mean()
        month_labels = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
        pattern = {month_labels[int(month) - 1]: round(float(value), 3) for month, value in month_means.items()}
        result["monthly_pattern"] = {"average_units_by_month": pattern}
        result["monthly_status"] = "EXPLORATORY_REVIEW" if constrained else "AVAILABLE"
    else:
        warnings.append("Recurring month-of-year seasonality requires at least 24 distinct months of history; one year is not enough to confirm an annual pattern.")

    result["seasonality_warnings"] = warnings
    result["history_span_days"] = span_days
    result["history_quality"] = quality
    return result
