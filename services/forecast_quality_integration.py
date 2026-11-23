"""Quality-aware orchestration for Inventra demand forecasting.

Keeps the forecasting engine's existing output shape and adds quality metadata.
This module is read-only and does not change database schema or stock.
"""
from __future__ import annotations

from typing import Any
from datetime import date, timedelta
import pandas as pd
from sqlalchemy.orm import Session

from services.forecasting_service import (
    forecast_demand,
    get_daily_sales,
    get_products_for_forecasting,
)
from services.sales_history_quality_service import (
    assess_sales_history_quality,
)


def forecast_product_with_quality(
    session: Session,
    product_id: int,
    horizon_days: int = 30,
    lookback_days: int = 180,
) -> dict[str, Any]:
    """Return forecast plus independently assessed sales-history quality."""
    quality = assess_sales_history_quality(
        session=session,
        product_id=product_id,
        lookback_days=lookback_days,
    )
    start_date = date.today() - timedelta(days=lookback_days - 1)
    sales = get_daily_sales(
            session=session,
            product_id=product_id,
            start_date=start_date,
        )
    if sales is None or sales.empty:
        forecast_result = forecast_demand(
            sales=pd.DataFrame(columns=["date", "quantity"]),
            horizon=horizon_days,
        )
    else:
        forecast_result = forecast_demand(sales=sales, horizon=horizon_days)

    # Do not confuse the model's own error rating with data sufficiency.
    forecast_result["history_quality"] = quality.to_dict()
    forecast_result["history_quality_level"] = quality.quality_level
    forecast_result["history_quality_warnings"] = list(quality.warnings)
    forecast_result["history_quality_recommendation"] = quality.forecast_recommendation

    # If sales history is not adequate, explicitly lower the operational
    # confidence status even when a baseline number can be generated.
    if quality.quality_level in {"INSUFFICIENT", "LOW"}:
        forecast_result["operational_quality_status"] = "Low confidence"
        forecast_result["operational_quality_level"] = "red"
    elif quality.quality_level == "MODERATE":
        forecast_result["operational_quality_status"] = "Moderate confidence — validate"
        forecast_result["operational_quality_level"] = "yellow"
    else:
        forecast_result["operational_quality_status"] = forecast_result.get(
            "quality_status", "Not assessed"
        )
        forecast_result["operational_quality_level"] = forecast_result.get(
            "quality_level", "yellow"
        )

    return forecast_result


def forecast_all_products_with_quality(
    session: Session,
    horizon_days: int = 30,
    lookback_days: int = 180,
) -> list[dict[str, Any]]:
    """Return a quality-aware forecast result for every active product."""
    results = []
    for product in get_products_for_forecasting(session):
        try:
            result = forecast_product_with_quality(
                session=session,
                product_id=product.id,
                horizon_days=horizon_days,
                lookback_days=lookback_days,
            )
            result["product_id"] = product.id
            result["product_name"] = product.name
            result["sku"] = product.sku
            results.append(result)
        except Exception as exc:
            results.append({
                "product_id": product.id,
                "product_name": product.name,
                "sku": product.sku,
                "status": "error",
                "message": f"Forecast could not be evaluated: {type(exc).__name__}: {str(exc)[:160]}",
                "forecast": pd.DataFrame(columns=["date", "predicted_demand"]),
                "metrics": None,
                "model_metrics": {},
                "baseline_metrics": {},
                "model_name": None,
                "history": pd.DataFrame(columns=["date", "quantity"]),
                "quality_status": "Unavailable",
                "quality_level": "red",
                "history_quality": None,
                "history_quality_level": "INSUFFICIENT",
                "history_quality_warnings": ["Forecast and history-quality assessment failed."],
                "history_quality_recommendation": "Do not rely on this forecast; review sales data and forecasting errors.",
                "operational_quality_status": "Unavailable",
                "operational_quality_level": "red",
            })
    return results
