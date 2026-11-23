"""Connect quality-aware demand forecasts to Inventra inventory recommendations.
This orchestration layer is read-only: it does not modify stock, sales, or schema.
Only forecasts with usable sales history are used for demand-based replenishment.
Products with insufficient/low-quality history still use the existing minimum-stock
rule inside ``analyze_inventory``.
"""
from __future__ import annotations
from math import isfinite
from typing import Any
import pandas as pd
from sqlalchemy.orm import Session
from services.forecast_quality_integration import forecast_all_products_with_quality
from intelligence.inventory_intelligence import analyze_inventory

_ACCEPTED_FORECAST_STATUSES = {"success", "baseline", "intermittent_baseline"}


def _average_forecast_demand(result: dict[str, Any]) -> float | None:
    """Return finite, non-negative mean predicted daily demand, or None."""
    forecast = result.get("forecast")
    if not isinstance(forecast, pd.DataFrame) or forecast.empty:
        return None
    if "predicted_demand" not in forecast.columns:
        return None

    values = pd.to_numeric(forecast["predicted_demand"], errors="coerce")
    # Fail closed: any invalid prediction means we do not feed this forecast
    # into purchasing recommendations.
    numeric = values.to_numpy(dtype=float, na_value=float("nan"))
    if len(numeric) == 0 or not all(isfinite(v) and v >= 0 for v in numeric):
        return None
    return float(numeric.mean())


def analyze_inventory_with_forecasts(
    session: Session,
    *,
    horizon_days: int = 30,
    lookback_days: int = 180,
    lead_time_days: int = 7,
    safety_stock_days: int = 3,
) -> dict[str, Any]:
    """Build inventory recommendations and explain which forecasts were trusted.
    A product's forecast is used only when its sales-history quality is USABLE and
    the forecasting engine returned an accepted status with valid predictions.
    Moderate/low/insufficient history is surfaced for review but is not used to
    drive demand-based order quantities. The existing minimum-stock threshold
    remains active for every product.
    """
    forecasts = forecast_all_products_with_quality(
        session=session,
        horizon_days=horizon_days,
        lookback_days=lookback_days,
    )

    demand_by_product: dict[int, float] = {}
    forecast_quality_by_product: dict[int, dict[str, Any]] = {}

    for result in forecasts:
        product_id = result.get("product_id")
        if not isinstance(product_id, int):
            continue

        history_quality = str(result.get("history_quality_level") or "INSUFFICIENT").upper()
        forecast_status = str(result.get("status") or "error").lower()
        average_demand = _average_forecast_demand(result)
        trusted = (
            history_quality == "USABLE"
            and forecast_status in _ACCEPTED_FORECAST_STATUSES
            and average_demand is not None
        )

        if trusted:
            demand_by_product[product_id] = average_demand
            reason = "Forecast used: sales history is usable and predictions passed validation."
        else:
            if history_quality in {"INSUFFICIENT", "LOW"}:
                reason = "Forecast not used for demand-based ordering because sales-history quality is low or insufficient."
            elif history_quality == "MODERATE":
                reason = "Forecast not used for demand-based ordering: history is moderate; manual validation is required."
            elif average_demand is None:
                reason = "Forecast not used because predictions were missing or invalid."
            else:
                reason = f"Forecast not used because forecast status was '{forecast_status}'."

        forecast_quality_by_product[product_id] = {
            "product_name": result.get("product_name"),
            "sku": result.get("sku"),
            "forecast_status": result.get("status", "error"),
            "history_quality_level": history_quality,
            "operational_quality_status": result.get("operational_quality_status", "Unavailable"),
            "history_quality_warnings": list(result.get("history_quality_warnings") or []),
            "history_quality_recommendation": result.get("history_quality_recommendation"),
            "average_forecast_daily_demand": average_demand,
            "forecast_used_for_inventory": trusted,
            "inventory_decision_note": reason,
            "forecast_error": result.get("message") if forecast_status == "error" else None,
        }

    recommendations = analyze_inventory(
        session=session,
        demand_by_product=demand_by_product,
        lead_time_days=lead_time_days,
        safety_stock_days=safety_stock_days,
    )

    return {
        "recommendations": recommendations,
        "forecast_quality_by_product": forecast_quality_by_product,
        "forecasted_product_count": len(forecasts),
        "trusted_forecast_count": len(demand_by_product),
        "read_only": True,
        "note": (
            "Forecasts with low, insufficient, or moderate sales-history quality are not used "
            "for demand-based ordering. Minimum-stock rules still apply. Review warnings before purchasing."
        ),
    }
