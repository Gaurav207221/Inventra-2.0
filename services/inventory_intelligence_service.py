"""Forecast-aware inventory intelligence with explicit uncertainty safeguards.
This service combines:
- forecast demand from the forecasting service,
- historical-sales quality from sales_history_quality_service,
- existing deterministic inventory rules from intelligence.inventory_intelligence.
It does not modify the database schema or write to the database.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from math import isfinite
from typing import Any
import pandas as pd
from services.forecasting_service import (
    forecast_demand,
    get_daily_sales,
    get_daily_sales_for_products,
    get_products_for_forecasting,
)
from services.sales_history_quality_service import (
    assess_sales_history_quality,
    assess_all_active_products_batched,
)
from intelligence.inventory_intelligence import analyze_inventory
from services.inventory_classification_service import classify_inventory
from services.inventory_metrics_service import (
    calculate_safety_stock,
    calculate_sales_velocity,
    calculate_stockout_prediction,
)
from services.inventory_seasonality_service import analyze_seasonality
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
# Only fully usable history may drive demand-based replenishment.
LOW_QUALITY_LEVELS = {"INSUFFICIENT", "LOW", "MODERATE"}

@dataclass
class ProductIntelligence:
    product_id: int
    product_name: str
    sku: str
    history_quality: str
    forecast_status: str
    forecast_daily_demand: float | None
    current_stock: float
    risk_level: str
    recommendation: str
    review_required: bool
    reasons: list[str]
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
        if not isfinite(number):
            return default
        return number
    except (TypeError, ValueError):
        return default


def _get_stock_map(session) -> dict[int, float]:
    """Read current stock directly from the existing Inventory model."""
    from models.inventory import Inventory

    rows = session.query(Inventory).all()
    return {int(row.product_id): _safe_float(row.quantity) for row in rows}

def _forecast_product_worker(
    sales: pd.DataFrame,
    horizon_days: int,
) -> dict[str, Any]:
    """Run demand forecasting for one product without database access."""
    return forecast_demand(
        sales=sales,
        horizon=horizon_days,
    )

def build_forecast_inputs(
    session,
    horizon_days: int = 30,
    lookback_days: int = 180,
    dead_stock_days: int = 90,
) -> tuple[dict[int, float], dict[int, dict[str, Any]], list[str]]:
    """Return reliable daily demand inputs plus per-product quality metadata.
    Low/insufficient-quality history is deliberately excluded from automated
    forecast-based reorder calculations. Those products are routed for review.
    """
    stage_start = perf_counter()
    total_start = perf_counter()
    products = get_products_for_forecasting(session)

    products_query_time = perf_counter() - stage_start
    products = get_products_for_forecasting(session)
    demand_by_product: dict[int, float] = {}
    quality_by_product: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    quality_assessment_time = 0.0
    sales_retrieval_time = 0.0
    forecast_execution_time = 0.0

    # Assess sales-history quality for all active products in batches.
    quality_by_id = {}
    sales_by_product = {}

    try:
        quality_start = perf_counter()

        quality_results = assess_all_active_products_batched(
            session,
            lookback_days=lookback_days,
        )

        quality_assessment_time = perf_counter() - quality_start

        quality_by_id = {
            int(result.product_id): result
            for result in quality_results
        }


        try:
            start_dates = {
                int(product.id): date.fromisoformat(
                    quality_by_id[int(product.id)].start_date
                )
                for product in products
                if int(product.id) in quality_by_id
            }

            sales_start = perf_counter()

            sales_by_product = get_daily_sales_for_products(
                session,
                start_dates,
            )

            sales_retrieval_time = perf_counter() - sales_start

        except Exception as exc:
            errors.append(
                f"Batch daily-sales retrieval failed; "
                f"using individual fallback: {type(exc).__name__}: {exc}"
            )

    except Exception as exc:
        errors.append(
            f"Batch quality assessment failed; using individual fallback: "
            f"{type(exc).__name__}: {exc}"
        )
    # Prepare eligible products for parallel forecasting.
    forecast_results = {}

    forecast_tasks = {}

    for product in products:
        product_id = int(product.id)
        quality = quality_by_id.get(product_id)
        sales = sales_by_product.get(product_id)

        if quality is None or sales is None:
            continue

        level = str(
            getattr(quality, "quality_level", "INSUFFICIENT")
        ).upper()

        if level not in LOW_QUALITY_LEVELS:
            forecast_tasks[product_id] = sales

    forecast_start = perf_counter()

    if forecast_tasks:
        try:
            with ProcessPoolExecutor(
                max_workers=min(4, len(forecast_tasks))
            ) as executor:

                futures = {
                    product_id: executor.submit(
                        _forecast_product_worker,
                        sales,
                        horizon_days,
                    )
                    for product_id, sales in forecast_tasks.items()
                }

                for product_id, future in futures.items():
                    try:
                        forecast_results[product_id] = future.result()
                    except Exception as exc:
                        errors.append(
                            f"Parallel forecast failed for product "
                            f"{product_id}: {type(exc).__name__}: {exc}"
                        )

        except Exception as exc:
            errors.append(
                f"Parallel forecasting unavailable; "
                f"using sequential fallback: {type(exc).__name__}: {exc}"
            )
    forecast_execution_time = perf_counter() - forecast_start

    for product in products:
        product_id = int(getattr(product, "id"))
        processing_start = perf_counter()
        product_name = str(getattr(product, "name", f"Product {product_id}"))
        try:
            quality = quality_by_id.get(product_id)
            # Preserve the original per-product fallback if batch assessment failed
            # or a product was not included in the batch result.
            if quality is None:
                quality = assess_sales_history_quality(
                    session,
                    product_id,
                    lookback_days=lookback_days,
                )
            sales = sales_by_product.get(product_id)

            if sales is None:
                sales = get_daily_sales(
                    session,
                    product_id,
                    start_date=date.fromisoformat(quality.start_date),
                )
            if sales is None:
                sales = pd.DataFrame()

            level = str(
                getattr(quality, "quality_level", "INSUFFICIENT")
            ).upper()

            if level in LOW_QUALITY_LEVELS:
                # Preserve sales data for velocity, seasonality and dead-stock analysis.
                # Skip expensive forecasting because the history cannot be trusted.
                forecast_result = {
                    "status": "skipped_low_quality",
                    "message": "Forecast skipped because sales-history quality is insufficient.",
                    "forecast": pd.DataFrame(
                        columns=["date", "predicted_demand"]
                    ),
                    "model_name": "Forecast Skipped",
                    "quality_status": "Unavailable",
                }
            else:
                forecast_result = forecast_results.get(product_id)

                # Sequential fallback if parallel execution failed or
                # this product was not included in the batch.
                if forecast_result is None:
                    forecast_result = _forecast_product_worker(
                        sales,
                        horizon_days,
                    )
            forecast_df = forecast_result.get("forecast")
            forecast_daily = None
            forecast_values_valid = False
            if isinstance(forecast_df, pd.DataFrame) and not forecast_df.empty:
                col = "predicted_demand"
                if col in forecast_df.columns:
                    predictions = pd.to_numeric(forecast_df[col], errors="coerce").to_numpy(dtype=float)
                    forecast_values_valid = bool(
                        len(predictions) > 0
                        and all(isfinite(value) and value >= 0 for value in predictions)
                    )
                    if forecast_values_valid:
                        forecast_daily = float(predictions.mean())

            warnings = list(getattr(quality, "warnings", []) or [])

            if level in LOW_QUALITY_LEVELS:
                    "Forecast execution skipped because sales-history quality "
                    "is insufficient for a trusted forecast."

            quality_dict = quality.to_dict() if hasattr(quality, "to_dict") else {}
            forecast_code = str(forecast_result.get("status", "")).lower()
            trusted = (
                level == "USABLE"
                and forecast_daily is not None
                and forecast_values_valid
                and forecast_code in {"success", "baseline"}
            )
            if not trusted:
                status = "LOW CONFIDENCE — MANUAL REVIEW"
                errors_or_warnings = warnings + [
                    "Forecast is not used for automatic replenishment unless sales history is USABLE and predictions are available."
                ]
            else:
                demand_by_product[product_id] = forecast_daily
                status = "USABLE"
                errors_or_warnings = warnings

            quantities = pd.to_numeric(sales.get("quantity", pd.Series(dtype=float)), errors="coerce")
            quantities = quantities.dropna().clip(lower=0)
            stockout_count = int(getattr(quality, "stockout_event_count", 0) or 0)
            stockout_dates = list(getattr(quality, "stockout_event_dates", []) or [])
            dead_window_start = date.today() - timedelta(days=dead_stock_days - 1)
            dead_stockout_count = sum(
                1 for value in stockout_dates
                if str(value)[:10] >= dead_window_start.isoformat()
            )
            dead_window_positive_days = 0
            if not sales.empty and {"date", "quantity"}.issubset(sales.columns):
                dead_window = sales.copy()
                dead_window["date"] = pd.to_datetime(dead_window["date"], errors="coerce").dt.date
                dead_window["quantity"] = pd.to_numeric(dead_window["quantity"], errors="coerce")
                dead_window = dead_window[
                    (dead_window["date"] >= dead_window_start)
                    & (dead_window["quantity"] > 0)
                ]
                dead_window_positive_days = int(dead_window["date"].nunique())
            daily_std = None
            if trusted and stockout_count == 0 and len(quantities) >= 2:
                candidate_std = float(quantities.std(ddof=1))
                if pd.notna(candidate_std) and candidate_std >= 0:
                    daily_std = candidate_std

            velocity = calculate_sales_velocity(
                getattr(quality, "total_units_sold", 0),
                max(1, int(getattr(quality, "calendar_days", lookback_days))),
                int(getattr(quality, "positive_sales_days", 0)),
                stockout_event_count=stockout_count,
                history_quality=level,
            )
            seasonality = analyze_seasonality(
                sales,
                history_quality=level,
                stockout_event_count=stockout_count,
            )
            positive_rows = sales.loc[pd.to_numeric(sales.get("quantity", 0), errors="coerce") > 0] if not sales.empty else pd.DataFrame()
            last_sale_date = None
            if not positive_rows.empty:
                last_sale_date = pd.to_datetime(positive_rows["date"], errors="coerce").max()
                last_sale_date = last_sale_date.date().isoformat() if pd.notna(last_sale_date) else None

            created_at = getattr(product, "created_at", None)
            if isinstance(created_at, datetime):
                product_age_days = max(0, (date.today() - created_at.date()).days + 1)
            elif isinstance(created_at, date):
                product_age_days = max(0, (date.today() - created_at).days + 1)
            else:
                product_age_days = int(getattr(quality, "calendar_days", lookback_days))

            quality_by_product[product_id] = {
                "product_id": product_id,
                "product_name": product_name,
                "history_quality": level,
                "forecast_status": status,
                "forecast_daily_demand": forecast_daily,
                "quality_details": quality_dict,
                "warnings": errors_or_warnings,
                "forecast_model": forecast_result.get("model_name", "Unknown"),
                "forecast_quality_status": forecast_result.get("quality_status", "Unknown"),
                "forecast_status_code": forecast_code or "unknown",
                "daily_demand_std": daily_std,
                "last_sale_date": last_sale_date,
                "positive_sales_days": int(getattr(quality, "positive_sales_days", 0)),
                "calendar_days": int(getattr(quality, "calendar_days", lookback_days)),
                "stockout_event_count": stockout_count,
                "product_observation_days": min(
                    int(getattr(quality, "calendar_days", lookback_days)),
                    product_age_days,
                ),
                "dead_stock_observation_days": min(dead_stock_days, lookback_days, product_age_days),
                "dead_stock_positive_sales_days": dead_window_positive_days,
                "dead_stock_stockout_event_count": dead_stockout_count,
                **velocity,
                "seasonality": seasonality,
            }
        except Exception as exc:
            quality_by_product[product_id] = {
                "product_id": product_id,
                "product_name": product_name,
                "history_quality": "UNAVAILABLE",
                "forecast_status": "UNAVAILABLE — MANUAL REVIEW",
                "forecast_daily_demand": None,
                "quality_details": {},
                "warnings": [f"Forecast/quality assessment failed: {type(exc).__name__}: {exc}"],
                "forecast_model": "Unavailable",
                "forecast_quality_status": "Unavailable",
                "forecast_status_code": "error",
                "daily_demand_std": None,
                "last_sale_date": None,
                "positive_sales_days": 0,
                "calendar_days": lookback_days,
                "product_observation_days": 0,
                "dead_stock_observation_days": 0,
                "dead_stock_positive_sales_days": 0,
                "dead_stock_stockout_event_count": 0,
                "stockout_event_count": 0,
                "sales_velocity_units_per_day": None,
                "sales_velocity_units_per_positive_day": None,
                "positive_sales_day_rate": None,
                "sales_velocity_status": "UNAVAILABLE",
                "seasonality": analyze_seasonality(None),
            }
            errors.append(f"{product_name}: {type(exc).__name__}: {exc}")
    processing_time = perf_counter() - processing_start
    total_time = perf_counter() - total_start

    print(" INVENTRA PERFORMANCE REPORT ")
    print(f"Product retrieval       : {products_query_time:.2f} sec")
    print(f"Quality assessment      : {quality_assessment_time:.2f} sec")
    print(f"Daily sales retrieval   : {sales_retrieval_time:.2f} sec")
    print(f"Parallel forecasting    : {forecast_execution_time:.2f} sec")
    print(f"Product processing      : {processing_time:.2f} sec")
    print(f"Total build time        : {total_time:.2f} sec")
    print(f"Products processed      : {len(quality_by_product)}")

    return demand_by_product, quality_by_product, errors


def get_inventory_intelligence(
    session,
    horizon_days: int = 30,
    lookback_days: int = 180,
    lead_time_days: int = 7,
    safety_stock_days: int = 3,
    service_level: float = 0.95,
    dead_stock_days: int = 90,
) -> dict[str, Any]:
    """Generate read-only inventory insights with quality-gated calculations."""
    if not isinstance(dead_stock_days, int) or dead_stock_days < 1:
        raise ValueError("dead_stock_days must be a positive integer.")
    inventory_start = perf_counter()

    demand_by_product, quality_by_product, errors = build_forecast_inputs(
        session,
        horizon_days=horizon_days,
        lookback_days=lookback_days,
        dead_stock_days=dead_stock_days,
    )
    forecast_input_time = perf_counter() - inventory_start

    safety_stock_by_product: dict[int, dict[str, Any]] = {}
    for product_id, meta in quality_by_product.items():
        if meta.get("history_quality") == "USABLE" and product_id in demand_by_product:
            safety_stock_by_product[product_id] = calculate_safety_stock(
                meta.get("daily_demand_std"),
                lead_time_days,
                service_level=service_level,
                fallback_daily_demand=demand_by_product[product_id],
                fallback_safety_stock_days=safety_stock_days,
            )

    # Existing rule engine remains the source of stock/risk calculations.
    base_recommendations = analyze_inventory(
        session,
        demand_by_product=demand_by_product,
        lead_time_days=lead_time_days,
        safety_stock_days=safety_stock_days,
        safety_stock_by_product=safety_stock_by_product,
    )

    stock_map = _get_stock_map(session)
    rows: list[dict[str, Any]] = []
    seen: set[int] = set()

    for rec in base_recommendations:
        data = asdict(rec) if hasattr(rec, "__dataclass_fields__") else dict(rec)
        product_id = int(data.get("product_id"))
        seen.add(product_id)
        meta = quality_by_product.get(product_id, {})
        level = meta.get("history_quality", "UNAVAILABLE")
        warnings = list(meta.get("warnings", []) or [])
        current_stock = _safe_float(
            data.get("current_stock", stock_map.get(product_id, 0.0))
        )
        risk = str(data.get("risk_level", "UNKNOWN")).upper()
        reasons = [str(data.get("recommendation", "Review current inventory position."))]

        forecast_status = str(
            meta.get("forecast_status", "Unavailable")
        ).upper()

        review_required = (
            level in LOW_QUALITY_LEVELS
            or level in {"UNAVAILABLE", "INSUFFICIENT"}
            or "MANUAL REVIEW" in forecast_status
        )
        if review_required:
            # Do not turn weak demand evidence into a confident reorder quantity.
            # Preserve urgent stock facts, but replace forecast-driven order advice.
            if current_stock <= 0:
                risk = "CRITICAL"
                recommendation = (
                    "Stock is zero. Verify recent sales and incoming orders, then "
                    "replenish promptly if this product is still active."
                )
            else:
                risk = "REVIEW"
                recommendation = (
                    "Manual review required: sales history is too sparse or unreliable "
                    "for an automatic forecast-based replenishment quantity."
                )
            reasons.append(f"Sales-history quality is {level}.")
            if meta.get("forecast_daily_demand") is not None:
                reasons.append(
                    f"Unvalidated forecast average: {meta['forecast_daily_demand']:.3f} units/day."
                )
        else:
            recommendation = str(data.get("recommendation", "Review inventory position."))
            if level == "MODERATE":
                recommendation += " Validate this recommendation because history quality is moderate."
                review_required = True

        quality_meta = quality_by_product.get(product_id, {})
        velocity_data = {
            key: quality_meta.get(key)
            for key in (
                "sales_velocity_units_per_day",
                "sales_velocity_units_per_positive_day",
                "positive_sales_day_rate",
                "sales_velocity_status",
            )
        }
        stockout_prediction = calculate_stockout_prediction(
            current_stock,
            meta.get("forecast_daily_demand"),
            reliable=(level == "USABLE" and not review_required),
        )
        classification = classify_inventory(
            current_stock=current_stock,
            maximum_stock=_safe_float(data.get("maximum_stock", 0.0)),
            days_of_cover=data.get("days_of_cover"),
            history_quality=level,
            positive_sales_days=int(meta.get("positive_sales_days", 0) or 0),
            observation_days=int(meta.get("dead_stock_observation_days", 0) or 0),
            stockout_event_count=int(meta.get("stockout_event_count", 0) or 0),
            dead_stock_positive_sales_days=int(meta.get("dead_stock_positive_sales_days", 0) or 0),
            dead_stock_stockout_event_count=int(meta.get("dead_stock_stockout_event_count", 0) or 0),
            dead_stock_observation_days=dead_stock_days,
        )
        row = {
            **data,
            **velocity_data,
            **stockout_prediction,
            **classification,
            "last_sale_date": meta.get("last_sale_date"),
            "seasonality": meta.get("seasonality", {}),
            "daily_demand_std": meta.get("daily_demand_std"),
            "service_level": service_level,
            "current_stock": current_stock,
            "risk_level": risk,
            "recommendation": recommendation,
            "history_quality": level,
            "forecast_status": meta.get("forecast_status", "Unavailable"),
            "forecast_daily_demand": meta.get("forecast_daily_demand"),
            "forecast_model": meta.get("forecast_model", "Unknown"),
            "review_required": review_required,
            "reasons": reasons,
            "warnings": warnings,
        }
        rows.append(row)

    # Products with failed quality assessment may not be present in the rule
    # engine output. Include them as review items rather than silently omitting.
    for product_id, meta in quality_by_product.items():
        if product_id in seen:
            continue
        rows.append({
            "product_id": product_id,
            "product_name": meta.get("product_name", f"Product {product_id}"),
            "sku": "",
            "current_stock": stock_map.get(product_id, 0.0),
            "risk_level": "REVIEW",
            "recommendation": "Manual review required; an inventory recommendation could not be generated safely.",
            "history_quality": meta.get("history_quality", "UNAVAILABLE"),
            "forecast_status": meta.get("forecast_status", "Unavailable"),
            "forecast_daily_demand": meta.get("forecast_daily_demand"),
            "forecast_model": meta.get("forecast_model", "Unknown"),
            "sales_velocity_units_per_day": meta.get("sales_velocity_units_per_day"),
            "sales_velocity_units_per_positive_day": meta.get("sales_velocity_units_per_positive_day"),
            "positive_sales_day_rate": meta.get("positive_sales_day_rate"),
            "sales_velocity_status": meta.get("sales_velocity_status", "UNAVAILABLE"),
            "predicted_stockout_date": date.today().isoformat() if stock_map.get(product_id, 0.0) <= 0 else None,
            "estimated_days_until_stockout": 0.0 if stock_map.get(product_id, 0.0) <= 0 else None,
            "stockout_prediction_status": "STOCKOUT_NOW" if stock_map.get(product_id, 0.0) <= 0 else "MANUAL_REVIEW_HISTORY_QUALITY",
            "last_sale_date": meta.get("last_sale_date"),
            "seasonality": meta.get("seasonality", {}),
            "safety_stock_quantity": 0.0,
            "safety_stock_method": "UNAVAILABLE",
            "reorder_point": 0.0,
            "inventory_classification": "REVIEW",
            "is_overstocked": False,
            "is_slow_moving": False,
            "is_dead_stock_candidate": False,
            "classification_review_required": True,
            "classification_note": "Manual review required because forecast/quality assessment was unavailable.",
            "review_required": True,
            "reasons": ["No usable recommendation was returned by the inventory rule engine."],
            "warnings": list(meta.get("warnings", []) or []),
            "suggested_order_quantity": 0,
        })

    # Stable, actionable ordering: critical, high, review, medium, excess, normal.
    order = {"CRITICAL": 0, "HIGH": 1, "REVIEW": 2, "MEDIUM": 3, "EXCESS": 4, "NORMAL": 5}
    rows.sort(key=lambda row: (order.get(str(row.get("risk_level", "")).upper(), 9),
                               str(row.get("product_name", "")).lower()))
    total_inventory_time = perf_counter() - inventory_start
    remaining_calculation_time = total_inventory_time - forecast_input_time

    print(" INVENTORY INTELLIGENCE REPORT ")
    print(f"Forecast input preparation : {forecast_input_time:.2f} sec")
    print(f"Inventory calculations    : {remaining_calculation_time:.2f} sec")
    print(f"Total execution time      : {total_inventory_time:.2f} sec")
    print(f"Recommendations generated : {len(rows)}")

    return {
        "recommendations": rows,
        "total_products": len(rows),
        "review_required_count": sum(bool(row.get("review_required")) for row in rows),
        "critical_count": sum(str(row.get("risk_level", "")).upper() == "CRITICAL" for row in rows),
        "high_count": sum(str(row.get("risk_level", "")).upper() == "HIGH" for row in rows),
        "excess_count": sum(str(row.get("risk_level", "")).upper() == "EXCESS" for row in rows),
        "errors": errors,
        "read_only": True,
        "note": "Inventory intelligence is advisory and does not modify stock, sales, or purchase orders.",
        "settings": {
            "horizon_days": horizon_days,
            "lookback_days": lookback_days,
            "lead_time_days": lead_time_days,
            "safety_stock_days": safety_stock_days,
            "service_level": service_level,
            "dead_stock_days": dead_stock_days,
        },
        "overstock_count": sum(bool(row.get("is_overstocked")) for row in rows),
        "slow_moving_count": sum(bool(row.get("is_slow_moving")) for row in rows),
        "dead_stock_candidate_count": sum(bool(row.get("is_dead_stock_candidate")) for row in rows),
    }
