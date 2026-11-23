"""Purchase-order-aware replenishment integration for Inventra 2.0.
Read-only: no inventory or purchase-order records are modified.
Uses the actual PurchaseOrder and PurchaseOrderItem fields:
- PurchaseOrder.status
- PurchaseOrderItem.purchase_order_id
- PurchaseOrderItem.product_id
- PurchaseOrderItem.quantity
- PurchaseOrderItem.received_quantity
"""
from __future__ import annotations
from datetime import date
from typing import Any
from services.inventory_intelligence_service import get_inventory_intelligence


def _number(value: Any, default: float = 0.0) -> float:
    """Convert a value to a finite number, using a safe fallback."""
    import math

    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError, OverflowError):
        return default
def validate_purchase_order_data(session) -> list[dict[str, Any]]:
    """Identify purchase-order inconsistencies without modifying records."""
    from models.purchase_order import PurchaseOrder, PurchaseOrderItem

    valid_statuses = {
        "DRAFT",
        "ORDERED",
        "PARTIALLY_RECEIVED",
        "RECEIVED",
    }

    issues = []

    orders = session.query(PurchaseOrder).all()

    for order in orders:
        status = str(order.status or "").strip().upper()

        if status not in valid_statuses:
            issues.append({
                "order_id": order.id,
                "order_number": order.order_number,
                "product_id": None,
                "issue": "UNEXPECTED_ORDER_STATUS",
                "message": (
                    f"Purchase order {order.order_number} has "
                    f"unexpected status: {order.status!r}."
                ),
            })

        items = (
            session.query(PurchaseOrderItem)
            .filter(
                PurchaseOrderItem.purchase_order_id == order.id
            )
            .all()
        )

        for item in items:
            ordered = _number(item.quantity, default=float("nan"))
            received = _number(
                item.received_quantity,
                default=float("nan"),
            )

            issue = None
            message = None

            if not ordered > 0:
                issue = "INVALID_ORDERED_QUANTITY"
                message = "Ordered quantity must be greater than zero."

            elif not received >= 0:
                issue = "INVALID_RECEIVED_QUANTITY"
                message = "Received quantity cannot be negative or invalid."

            elif received > ordered:
                issue = "RECEIVED_EXCEEDS_ORDERED"
                message = (
                    "Received quantity exceeds the ordered quantity."
                )

            if issue:
                issues.append({
                    "order_id": order.id,
                    "order_number": order.order_number,
                    "product_id": item.product_id,
                    "issue": issue,
                    "message": message,
                })

    return issues

def _purchase_order_issues_by_product(
    issues: list[dict[str, Any]],
) -> dict[int, list[dict[str, Any]]]:
    """Group purchase-order validation issues by affected product."""
    issues_by_product: dict[int, list[dict[str, Any]]] = {}

    for issue in issues:
        product_id = issue.get("product_id")

        if product_id is None:
            continue

        try:
            product_id = int(product_id)
        except (TypeError, ValueError, OverflowError):
            continue

        issues_by_product.setdefault(product_id, []).append(issue)

    return issues_by_product

def _incoming_by_product(session) -> dict[int, float]:
    """Calculate remaining incoming stock from valid, eligible purchase orders."""
    import math

    from models.purchase_order import PurchaseOrder, PurchaseOrderItem

    eligible_statuses = {"ORDERED", "PARTIALLY_RECEIVED"}

    orders = session.query(PurchaseOrder).all()

    eligible_order_ids = {
        int(order.id)
        for order in orders
        if str(order.status or "").strip().upper() in eligible_statuses
    }

    if not eligible_order_ids:
        return {}

    items = (
        session.query(PurchaseOrderItem)
        .filter(
            PurchaseOrderItem.purchase_order_id.in_(eligible_order_ids)
        )
        .all()
    )

    incoming: dict[int, float] = {}

    for item in items:
        ordered = _number(item.quantity, default=float("nan"))
        received = _number(item.received_quantity, default=float("nan"))

        # Exclude invalid data instead of counting misleading incoming stock.
        if not math.isfinite(ordered) or not math.isfinite(received):
            continue

        if ordered <= 0 or received < 0 or received > ordered:
            continue

        remaining = ordered - received

        if remaining > 0:
            product_id = int(item.product_id)
            incoming[product_id] = incoming.get(product_id, 0.0) + remaining

    return incoming

def get_inventory_intelligence_with_incoming(
    session,
    horizon_days: int = 30,
    lookback_days: int = 180,
    lead_time_days: int = 7,
    safety_stock_days: int = 3,
    service_level: float = 0.95,
    dead_stock_days: int = 90,
) -> dict[str, Any]:
    """Enrich inventory recommendations with outstanding PO quantities."""
    result = get_inventory_intelligence(
        session,
        horizon_days=horizon_days,
        lookback_days=lookback_days,
        lead_time_days=lead_time_days,
        safety_stock_days=safety_stock_days,
        service_level=service_level,
        dead_stock_days=dead_stock_days,
    )

    purchase_order_issues = validate_purchase_order_data(session)

    issues_by_product = _purchase_order_issues_by_product(
        purchase_order_issues
    )

    has_order_level_issues = any(
        issue.get("product_id") is None
        for issue in purchase_order_issues
    )

    incoming = _incoming_by_product(session)
    updated_rows = []

    for original in result.get("recommendations", []):
        row = dict(original)
        product_id = int(row.get("product_id", 0))
        incoming_qty = incoming.get(product_id, 0.0)
        current_stock = _number(row.get("current_stock", 0.0))
        suggested = max(0.0, _number(row.get("suggested_order_quantity", 0.0)))

        row["incoming_purchase_order_quantity"] = incoming_qty
        row["inventory_position_including_incoming"] = current_stock + incoming_qty

        product_issues = issues_by_product.get(product_id, [])

        row["purchase_order_data_issues"] = product_issues

        if product_issues or has_order_level_issues:
            row["review_required"] = True
            row["adjusted_suggested_order_quantity"] = 0.0
            row["replenishment_action"] = "MANUAL REVIEW"

            if product_issues:
                row["replenishment_explanation"] = (
                    "Purchase-order data inconsistencies were detected "
                    "for this product. Verify the affected purchase "
                    "orders and quantities before making a "
                    "replenishment decision."
                )
            else:
                row["replenishment_explanation"] = (
                    "An order-level purchase-order data inconsistency "
                    "was detected. Verify unexpected purchase-order "
                    "statuses before relying on replenishment "
                    "recommendations."
                )

        elif row.get("review_required"):
            row["adjusted_suggested_order_quantity"] = 0.0
            row["replenishment_action"] = "MANUAL REVIEW"
            row["replenishment_explanation"] = (
                "Sales-history quality does not support an automatic "
                "replenishment quantity. Verify demand, stock and incoming "
                "purchase orders manually."
            )

        else:
            daily_demand = _number(
                row.get("forecast_daily_demand"),
                default=0.0,
            )

            # Estimate stock coverage using the existing demand forecast.
            if daily_demand > 0:
                days_until_stockout = current_stock / daily_demand
                row["estimated_days_until_stockout"] = round(
                    days_until_stockout,
                    2,
                )
            else:
                days_until_stockout = None
                row["estimated_days_until_stockout"] = None

            # Treat stock coverage within lead time plus safety stock
            # as requiring urgent review.
            urgent_stock_risk = (
                days_until_stockout is not None
                and days_until_stockout
                <= max(0, lead_time_days) + max(0, safety_stock_days)
            )

            if urgent_stock_risk:
                # Do not assume outstanding stock will arrive in time.
                # Retain the original recommendation for human review.
                row["adjusted_suggested_order_quantity"] = suggested
                row["review_required"] = True

                if incoming_qty > 0:
                    row["replenishment_action"] = (
                        "URGENT REORDER REVIEW — INCOMING ETA UNCONFIRMED"
                    )
                    row["replenishment_explanation"] = (
                        f"Estimated stock coverage is only "
                        f"{days_until_stockout:.1f} days, within the "
                        f"lead-time and safety-stock window. Outstanding "
                        f"purchase orders total {incoming_qty:.3f} units, "
                        "but their delivery timing is unknown. Verify the "
                        "supplier ETA and review an urgent replenishment "
                        "decision before relying on incoming stock."
                    )
                else:
                    row["replenishment_action"] = "URGENT REORDER REVIEW"
                    row["replenishment_explanation"] = (
                        f"Estimated stock coverage is only "
                        f"{days_until_stockout:.1f} days, within the "
                        f"lead-time and safety-stock window. No eligible "
                        "incoming purchase-order quantity was found. "
                        "Review replenishment urgently."
                    )

            else:
                adjusted = max(0.0, suggested - incoming_qty)
                row["adjusted_suggested_order_quantity"] = adjusted

                if incoming_qty > 0 and adjusted == 0:
                    row["replenishment_action"] = (
                        "WAIT / VERIFY INCOMING"
                    )
                    row["replenishment_explanation"] = (
                        "Outstanding purchase-order quantities cover the "
                        "current suggested quantity. Confirm supplier status "
                        "and expected delivery date before deciding to wait."
                    )

                elif adjusted > 0:
                    row["replenishment_action"] = "REVIEW REORDER"
                    row["replenishment_explanation"] = (
                        "Additional quantity is indicated after accounting "
                        "for outstanding purchase orders. Verify supplier "
                        "status, expected delivery and the recommendation "
                        "before creating a new order."
                    )

                else:
                    row["replenishment_action"] = (
                        "NO NEW ORDER INDICATED"
                    )
                    row["replenishment_explanation"] = (
                        "No positive additional quantity was calculated "
                        "from the current recommendation. Continue "
                        "monitoring stock and incoming orders."
                    )

        updated_rows.append(row)

    result["recommendations"] = updated_rows
    result["incoming_stock_total_units"] = sum(incoming.values())
    result["incoming_stock_by_product"] = incoming
    result["safety_note"] = (
        "Incoming stock includes remaining quantities on eligible non-draft, "
        "non-cancelled purchase orders. Confirm order status and ETA before acting."
    )
    result["purchase_order_validation_issues"] = purchase_order_issues
    result["purchase_order_validation_issue_count"] = len(
        purchase_order_issues
    )
    return result
