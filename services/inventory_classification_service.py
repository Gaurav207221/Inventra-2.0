"""Rule-based inventory classification for overstock and slow/dead stock candidates."""
from __future__ import annotations

from typing import Any


def classify_inventory(
    *,
    current_stock: float,
    maximum_stock: float,
    days_of_cover: float | None,
    history_quality: str,
    positive_sales_days: int,
    observation_days: int,
    stockout_event_count: int = 0,
    dead_stock_positive_sales_days: int | None = None,
    dead_stock_stockout_event_count: int | None = None,
    slow_moving_cover_days: int = 90,
    overstock_cover_days: int = 180,
    dead_stock_observation_days: int = 90,
) -> dict[str, Any]:
    """Classify inventory conservatively; dead stock is always a review candidate."""
    if min(slow_moving_cover_days, overstock_cover_days, dead_stock_observation_days) < 1:
        raise ValueError("Classification thresholds must be positive integers.")

    stock = max(0.0, float(current_stock or 0.0))
    maximum = max(0.0, float(maximum_stock or 0.0))
    quality = str(history_quality or "UNKNOWN").upper()
    reliable = quality == "USABLE" and stockout_event_count == 0

    overstocked = bool(maximum > 0 and stock > maximum)
    if not overstocked and reliable and days_of_cover is not None:
        overstocked = float(days_of_cover) > overstock_cover_days

    dead_window_positive_days = (
        positive_sales_days
        if dead_stock_positive_sales_days is None
        else int(dead_stock_positive_sales_days)
    )
    dead_window_stockout_events = (
        stockout_event_count
        if dead_stock_stockout_event_count is None
        else int(dead_stock_stockout_event_count)
    )
    dead_candidate = bool(
        stock > 0
        and observation_days >= dead_stock_observation_days
        and dead_window_positive_days == 0
        and dead_window_stockout_events == 0
    )
    slow_moving = bool(
        not dead_candidate
        and stock > 0
        and reliable
        and positive_sales_days > 0
        and days_of_cover is not None
        and float(days_of_cover) > slow_moving_cover_days
    )

    if dead_candidate:
        classification = "DEAD_STOCK_CANDIDATE"
        review_required = True
        note = (
            "No completed sales were recorded during the observation window. "
            "This is a candidate only; verify demand, product status and records manually."
        )
    elif overstocked:
        classification = "OVERSTOCKED"
        review_required = False
        note = "Stock exceeds the configured maximum or reliable demand-based coverage threshold."
    elif slow_moving:
        classification = "SLOW_MOVING"
        review_required = False
        note = "Recorded demand is low relative to current stock coverage."
    elif not reliable:
        classification = "REVIEW"
        review_required = True
        note = "History quality or stockout evidence is insufficient for demand-based classification."
    else:
        classification = "HEALTHY"
        review_required = False
        note = "No configured overstock, slow-moving or dead-stock condition was detected."

    return {
        "inventory_classification": classification,
        "is_overstocked": overstocked,
        "is_slow_moving": slow_moving,
        "is_dead_stock_candidate": dead_candidate,
        "classification_review_required": review_required,
        "classification_note": note,
    }
