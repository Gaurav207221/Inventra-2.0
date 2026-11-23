from dataclasses import dataclass
from math import ceil, isfinite

from sqlalchemy import select
from sqlalchemy.orm import Session

from models.product import Product
from models.inventory import Inventory
from models.supplier import Supplier


@dataclass
class InventoryRecommendation:
    product_id: int
    product_name: str
    sku: str
    current_stock: float
    minimum_stock: float
    maximum_stock: float
    average_daily_demand: float
    days_of_cover: float | None
    reorder_point: float
    suggested_order_quantity: float
    risk_level: str
    recommendation: str
    supplier_name: str | None
    safety_stock_quantity: float
    safety_stock_method: str


def _to_float(value) -> float:
    """Safely convert numeric database values to float."""
    if value is None:
        return 0.0
    return float(value)


def _validated_daily_demand(value) -> float:
    """Return finite, non-negative demand; treat invalid values as unknown (zero)."""
    try:
        demand = _to_float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0

    if not isfinite(demand) or demand < 0:
        return 0.0
    return demand


def analyze_inventory(
    session: Session,
    demand_by_product: dict[int, float] | None = None,
    lead_time_days: int = 7,
    safety_stock_days: int = 3,
    safety_stock_by_product: dict[int, dict[str, float | str]] | None = None,
) -> list[InventoryRecommendation]:
    """Analyze active products and generate read-only replenishment recommendations.
    Products without a valid forecast use zero demand. The minimum-stock
    threshold remains active independently of demand forecasts.
    """
    if lead_time_days < 0:
        raise ValueError("Lead time cannot be negative.")
    if safety_stock_days < 0:
        raise ValueError("Safety stock days cannot be negative.")

    demand_by_product = demand_by_product or {}
    safety_stock_by_product = safety_stock_by_product or {}
    statement = (
        select(Product, Inventory, Supplier)
        .outerjoin(Inventory, Inventory.product_id == Product.id)
        .outerjoin(Supplier, Supplier.id == Product.preferred_supplier_id)
        .where(Product.is_active.is_(True))
        .order_by(Product.name)
    )
    rows = session.execute(statement).all()
    recommendations = []

    for product, inventory, supplier in rows:
        current_stock = _to_float(inventory.quantity) if inventory is not None else 0.0
        minimum_stock = _to_float(product.min_stock)
        maximum_stock = _to_float(product.max_stock)

        # Validate demand here too: callers may bypass the forecast orchestrator.
        average_daily_demand = _validated_daily_demand(
            demand_by_product.get(product.id, 0.0)
        )
        days_of_cover = (
            current_stock / average_daily_demand
            if average_daily_demand > 0
            else None
        )
        supplied_safety = safety_stock_by_product.get(product.id)
        if supplied_safety is not None:
            safety_stock_quantity = _validated_daily_demand(
                supplied_safety.get("safety_stock_quantity", 0.0)
            )
            safety_stock_method = str(supplied_safety.get("safety_stock_method", "STATISTICAL"))
        else:
            safety_stock_quantity = average_daily_demand * safety_stock_days
            safety_stock_method = "FIXED_DAYS_FALLBACK"
        reorder_point = average_daily_demand * lead_time_days + safety_stock_quantity

        should_reorder = (
            current_stock <= minimum_stock
            or (average_daily_demand > 0 and current_stock <= reorder_point)
        )

        if current_stock <= 0:
            risk_level = "CRITICAL"
        elif (
            average_daily_demand > 0
            and days_of_cover is not None
            and days_of_cover <= lead_time_days
        ):
            risk_level = "HIGH"
        elif should_reorder:
            risk_level = "MEDIUM"
        elif maximum_stock > 0 and current_stock > maximum_stock:
            risk_level = "EXCESS"
        else:
            risk_level = "NORMAL"

        if should_reorder:
            target_stock = max(minimum_stock, reorder_point)
            if maximum_stock > 0:
                target_stock = min(target_stock, maximum_stock)
            suggested_order_quantity = max(0.0, ceil(target_stock - current_stock))

            if current_stock <= 0:
                recommendation = "Urgent replenishment review required."
            elif risk_level == "HIGH":
                recommendation = "Prioritize replenishment; stock may not cover supplier lead time."
            else:
                recommendation = "Review replenishment and supplier availability."
        elif risk_level == "EXCESS":
            suggested_order_quantity = 0.0
            recommendation = "Avoid additional purchasing; review excess stock."
        else:
            suggested_order_quantity = 0.0
            recommendation = "Stock level is currently within the configured thresholds."

        recommendations.append(
            InventoryRecommendation(
                product_id=product.id,
                product_name=product.name,
                sku=product.sku,
                current_stock=current_stock,
                minimum_stock=minimum_stock,
                maximum_stock=maximum_stock,
                average_daily_demand=average_daily_demand,
                days_of_cover=days_of_cover,
                reorder_point=round(reorder_point, 2),
                suggested_order_quantity=suggested_order_quantity,
                risk_level=risk_level,
                recommendation=recommendation,
                supplier_name=supplier.name if supplier else None,
                safety_stock_quantity=round(safety_stock_quantity, 3),
                safety_stock_method=safety_stock_method,
            )
        )

    priority = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "EXCESS": 3, "NORMAL": 4}
    recommendations.sort(
        key=lambda item: (
            priority.get(item.risk_level, 5),
            item.days_of_cover if item.days_of_cover is not None else float("inf"),
            item.product_name.lower(),
        )
    )
    return recommendations
