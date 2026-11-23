"""Phase 7 deterministic, read-only business recommendation engine.

Consumes Phase 6 inventory intelligence and combines it with sales trends and
supplier relationships. It never writes inventory, sales, or purchase orders.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from math import ceil, isfinite
from typing import Any

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session

from models.inventory import Inventory
from models.product import Product
from models.purchase_order import PurchaseOrder, PurchaseOrderItem
from models.sales import Sale, SaleItem
from models.supplier import Supplier


def _number(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if isfinite(result) else default


def _safe_pct_change(current: float, previous: float) -> float | None:
    if previous <= 0:
        return None
    return round((current - previous) / previous * 100.0, 2)


def _trend_label(change_pct: float | None, threshold_pct: float) -> str:
    if change_pct is None:
        return "INSUFFICIENT_COMPARABLE_HISTORY"
    if change_pct <= -threshold_pct:
        return "DECLINING"
    if change_pct >= threshold_pct:
        return "GROWING"
    return "STABLE"


def _supplier_recommendations(
    products: list[Product],
    suppliers: dict[int, Supplier],
    po_history: dict[tuple[int, int], int],
) -> dict[int, dict[str, Any] | None]:
    """Prefer configured supplier; otherwise use prior product PO history."""
    result: dict[int, dict[str, Any] | None] = {}
    for product in products:
        preferred_id = product.preferred_supplier_id
        preferred = suppliers.get(int(preferred_id)) if preferred_id else None
        if preferred is not None and preferred.is_active:
            result[product.id] = {
                "supplier_id": preferred.id,
                "supplier_name": preferred.name,
                "basis": "PREFERRED_SUPPLIER",
                "confidence": "MEDIUM",
                "explanation": "This is the product's configured preferred supplier; verify current price, availability and ETA.",
            }
            continue

        candidates = [
            (count, supplier_id)
            for (product_id, supplier_id), count in po_history.items()
            if product_id == product.id
            and count > 0
            and supplier_id in suppliers
            and suppliers[supplier_id].is_active
        ]
        if candidates:
            # Deterministic tie-break by supplier name then ID.
            candidates.sort(
                key=lambda item: (
                    -item[0],
                    suppliers[item[1]].name.casefold(),
                    item[1],
                )
            )
            count, supplier_id = candidates[0]
            supplier = suppliers[supplier_id]
            result[product.id] = {
                "supplier_id": supplier.id,
                "supplier_name": supplier.name,
                "basis": "PREVIOUS_PURCHASE_ORDERS",
                "confidence": "MEDIUM",
                "explanation": (
                    f"This supplier appears on {count} previous purchase order(s) "
                    "for this product; price, availability and delivery time "
                    "still need confirmation."
                ),
            }
        else:
            result[product.id] = None
    return result


def build_business_recommendations(
    session: Session,
    inventory_intelligence: dict[str, Any],
    *,
    period_days: int = 30,
    decline_threshold_pct: float = 20.0,
) -> dict[str, Any]:
    """Build explainable product recommendations using read-only queries.

    Sales trend compares two adjacent, equal-length calendar windows ending
    today. Only COMPLETED sales are included. Supplier ranking uses the
    preferred supplier or historical PO association, never guessed suitability.
    """
    if not isinstance(period_days, int) or not 7 <= period_days <= 365:
        raise ValueError("period_days must be an integer from 7 to 365.")
    if not isinstance(decline_threshold_pct, (int, float)) or not 0 < float(decline_threshold_pct) < 100:
        raise ValueError("decline_threshold_pct must be between 0 and 100.")

    now = datetime.now()
    current_start = now - timedelta(days=period_days)
    previous_start = now - timedelta(days=2 * period_days)

    products = list(
        session.scalars(
            select(Product)
            .where(Product.is_active.is_(True))
            .order_by(Product.name.asc(), Product.id.asc())
        ).all()
    )
    if not products:
        return {
            "generated_at": now.isoformat(timespec="seconds"),
            "period_days": period_days,
            "total_products": 0,
            "recommendations": [],
            "summary": {
                "restock": 0, "critical": 0, "declining": 0,
                "high_performing": 0, "supplier_unavailable": 0,
            },
            "read_only": True,
        }

    product_ids = [int(p.id) for p in products]
    inventory_rows = session.execute(
        select(Inventory.product_id, Inventory.quantity)
        .where(Inventory.product_id.in_(product_ids))
    ).all()
    stock_by_id = {int(pid): _number(qty) for pid, qty in inventory_rows}

    current_units_expr = func.sum(
        case((Sale.created_at >= current_start, SaleItem.quantity), else_=0)
    )
    previous_units_expr = func.sum(
        case(
            (
                (Sale.created_at >= previous_start)
                & (Sale.created_at < current_start),
                SaleItem.quantity,
            ),
            else_=0,
        )
    )
    current_revenue_expr = func.sum(
        case((Sale.created_at >= current_start, SaleItem.line_total), else_=0)
    )
    previous_revenue_expr = func.sum(
        case(
            (
                (Sale.created_at >= previous_start)
                & (Sale.created_at < current_start),
                SaleItem.line_total,
            ),
            else_=0,
        )
    )
    sales_rows = session.execute(
        select(
            SaleItem.product_id,
            current_units_expr.label("current_units"),
            previous_units_expr.label("previous_units"),
            current_revenue_expr.label("current_revenue"),
            previous_revenue_expr.label("previous_revenue"),
        )
        .join(Sale, Sale.id == SaleItem.sale_id)
        .where(
            Sale.status == "COMPLETED",
            Sale.created_at >= previous_start,
            Sale.created_at < now,
            SaleItem.product_id.in_(product_ids),
        )
        .group_by(SaleItem.product_id)
    ).all()

    sales_by_id = {
        int(row.product_id): {
            "current_units": _number(row.current_units),
            "previous_units": _number(row.previous_units),
            "current_revenue": _number(row.current_revenue),
            "previous_revenue": _number(row.previous_revenue),
        }
        for row in sales_rows
    }

    suppliers = {
        int(s.id): s
        for s in session.scalars(
            select(Supplier).where(Supplier.is_active.is_(True))
        ).all()
    }
    po_rows = session.execute(
        select(
            PurchaseOrderItem.product_id,
            PurchaseOrder.supplier_id,
            func.count(PurchaseOrderItem.id).label("po_count"),
        )
        .join(
            PurchaseOrder,
            PurchaseOrder.id == PurchaseOrderItem.purchase_order_id,
        )
        .where(
            PurchaseOrder.status.in_(("ORDERED", "PARTIALLY_RECEIVED", "RECEIVED")),
            PurchaseOrderItem.product_id.in_(product_ids),
        )
        .group_by(PurchaseOrderItem.product_id, PurchaseOrder.supplier_id)
    ).all()
    po_history = {
        (int(row.product_id), int(row.supplier_id)): int(row.po_count)
        for row in po_rows
    }
    supplier_by_product = _supplier_recommendations(products, suppliers, po_history)

    inventory_rows_by_id = {
        int(row.get("product_id")): row
        for row in inventory_intelligence.get("recommendations", [])
        if isinstance(row, dict) and row.get("product_id") is not None
    }

    # Top quintile by completed sales revenue; at least one completed sale is required.
    sold_products = [
        (pid, metrics["current_revenue"])
        for pid, metrics in sales_by_id.items()
        if metrics["current_units"] > 0 and metrics["current_revenue"] > 0
    ]
    sold_products.sort(key=lambda item: (-item[1], item[0]))
    performer_count = max(1, ceil(len(sold_products) * 0.20)) if sold_products else 0
    top_performer_ids = {pid for pid, _ in sold_products[:performer_count]}

    recommendations: list[dict[str, Any]] = []
    for product in products:
        pid = int(product.id)
        phase6 = inventory_rows_by_id.get(pid, {})
        sales = sales_by_id.get(
            pid,
            {
                "current_units": 0.0, "previous_units": 0.0,
                "current_revenue": 0.0, "previous_revenue": 0.0,
            },
        )
        current_units = sales["current_units"]
        previous_units = sales["previous_units"]
        units_change = _safe_pct_change(current_units, previous_units)
        revenue_change = _safe_pct_change(
            sales["current_revenue"], sales["previous_revenue"]
        )
        trend = _trend_label(units_change, float(decline_threshold_pct))
        supplier = supplier_by_product.get(pid)
        risk = str(phase6.get("risk_level", "UNKNOWN")).upper()
        action = str(phase6.get("replenishment_action", "")).upper()
        review_required = bool(phase6.get("review_required", True))
        adjusted_qty = max(
            0.0,
            _number(
                phase6.get(
                    "adjusted_suggested_order_quantity",
                    phase6.get("suggested_order_quantity", 0),
                )
            ),
        )
        is_critical = risk == "CRITICAL"
        is_high_risk = risk == "HIGH"
        restock = (
            is_critical
            or is_high_risk
            or (
                adjusted_qty > 0
                and action not in {"NO NEW ORDER INDICATED", "WAIT / VERIFY INCOMING"}
            )
        )
        high_performer = pid in top_performer_ids

        if restock:
            reasons = list(phase6.get("reasons") or [])
            if not reasons:
                reasons.append(
                    f"Phase 6 classified this product as {risk} inventory risk."
                )
            if phase6.get("predicted_stockout_date"):
                reasons.append(
                    f"Estimated stockout date: {phase6['predicted_stockout_date']}."
                )
            if review_required:
                reasons.append(
                    "Manual verification is required; do not treat the quantity as an automatic order."
                )
            recommendations.append({
                "type": "RESTOCK",
                "priority": "CRITICAL" if is_critical else ("HIGH" if is_high_risk else "MEDIUM"),
                "product_id": pid,
                "product_name": product.name,
                "sku": product.sku,
                "current_stock": stock_by_id.get(pid, 0.0),
                "recommended_quantity": adjusted_qty if not review_required else None,
                "suggested_quantity_for_review": adjusted_qty,
                "supplier": supplier,
                "review_required": review_required or supplier is None,
                "confidence": "HIGH" if not review_required and supplier else "MEDIUM",
                "action": action or "REVIEW REPLENISHMENT",
                "reasons": reasons,
                "metrics": {
                    "risk_level": risk,
                    "days_of_cover": phase6.get("days_of_cover"),
                    "reorder_point": phase6.get("reorder_point"),
                    "incoming_quantity": phase6.get("incoming_purchase_order_quantity", 0.0),
                    "stockout_date": phase6.get("predicted_stockout_date"),
                },
            })

        if trend == "DECLINING":
            recommendations.append({
                "type": "DECLINING_SALES",
                "priority": "MEDIUM",
                "product_id": pid,
                "product_name": product.name,
                "sku": product.sku,
                "current_stock": stock_by_id.get(pid, 0.0),
                "recommended_quantity": None,
                "supplier": None,
                "review_required": True,
                "confidence": "MEDIUM",
                "action": "INVESTIGATE SALES DECLINE",
                "reasons": [
                    f"Completed units sold fell {abs(units_change):.1f}% versus the previous {period_days}-day period.",
                    "Review pricing, availability, promotion, seasonality and local demand before changing purchasing plans.",
                ],
                "metrics": {
                    "current_period_units": current_units,
                    "previous_period_units": previous_units,
                    "units_change_pct": units_change,
                    "revenue_change_pct": revenue_change,
                    "period_days": period_days,
                },
            })

        if high_performer:
            recommendations.append({
                "type": "HIGH_PERFORMER",
                "priority": "INFO",
                "product_id": pid,
                "product_name": product.name,
                "sku": product.sku,
                "current_stock": stock_by_id.get(pid, 0.0),
                "recommended_quantity": None,
                "supplier": supplier,
                "review_required": False,
                "confidence": "MEDIUM",
                "action": "MONITOR AVAILABILITY",
                "reasons": [
                    "Product is in the top 20% of active products by completed-sales revenue in the current comparison period.",
                    "A strong sales result is not by itself a purchase order recommendation; check stock and margin.",
                ],
                "metrics": {
                    "current_period_units": current_units,
                    "current_period_revenue": sales["current_revenue"],
                    "previous_period_revenue": sales["previous_revenue"],
                    "revenue_change_pct": revenue_change,
                },
            })

    priority_order = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "INFO": 3}
    type_order = {"RESTOCK": 0, "DECLINING_SALES": 1, "HIGH_PERFORMER": 2}
    recommendations.sort(
        key=lambda row: (
            priority_order.get(row["priority"], 9),
            type_order.get(row["type"], 9),
            row["product_name"].casefold(),
            row["product_id"],
        )
    )

    restock_rows = [r for r in recommendations if r["type"] == "RESTOCK"]
    return {
        "generated_at": now.isoformat(timespec="seconds"),
        "period_days": period_days,
        "total_products": len(products),
        "recommendations": recommendations,
        "summary": {
            "restock": len(restock_rows),
            "critical": sum(r["priority"] == "CRITICAL" for r in restock_rows),
            "declining": sum(r["type"] == "DECLINING_SALES" for r in recommendations),
            "high_performing": sum(r["type"] == "HIGH_PERFORMER" for r in recommendations),
            "supplier_unavailable": sum(
                r["type"] == "RESTOCK" and r["supplier"] is None
                for r in recommendations
            ),
        },
        "sales_comparison": {
            "current_period_start": current_start.date().isoformat(),
            "previous_period_start": previous_start.date().isoformat(),
            "current_period_end": now.date().isoformat(),
            "completed_sales_only": True,
            "decline_threshold_pct": float(decline_threshold_pct),
        },
        "read_only": True,
        "note": (
            "Advisory only. Recommendations do not change inventory, sales or purchase orders. "
            "Confirm supplier price, stock availability and delivery ETA before ordering."
        ),
    }
