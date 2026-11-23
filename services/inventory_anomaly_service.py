"""Read-only anomaly detection for inventory movements.
This service identifies unusual stock activity for human review.
It never changes inventory or creates stock movements.
"""

from collections import defaultdict
from decimal import Decimal
from statistics import median
from sqlalchemy import select
from sqlalchemy.orm import Session
from models import InventoryMovement, Product

MIN_HISTORY_MOVEMENTS = 5
LARGE_MOVEMENT_MIN_QUANTITY = Decimal("10")
LARGE_MOVEMENT_MULTIPLIER = Decimal("3")
RAPID_MOVEMENT_WINDOW_MINUTES = 10
RAPID_MOVEMENT_THRESHOLD = 5


def _decimal(value) -> Decimal:
    """Convert a numeric value to Decimal safely."""
    return Decimal(str(value or 0))


def _movement_quantity(movement: InventoryMovement) -> Decimal:
    """Return the absolute quantity of a stock movement."""
    return abs(_decimal(movement.quantity_delta))


def _severity(quantity: Decimal, baseline: Decimal) -> str:
    """Assign severity using the movement-to-baseline ratio."""
    if baseline > 0 and quantity >= baseline * 5:
        return "HIGH"
    return "MEDIUM"


def detect_inventory_anomalies(
    session: Session,
    product_id: int | None = None,
    limit: int = 5000,
) -> dict:
    """Detect unusual inventory movements without modifying data.
    Returns a report containing anomalies and detection metadata.
    Products with insufficient movement history are marked as
    low-confidence when evaluating unusually large movements.
    """

    if limit < 1 or limit > 20000:
        raise ValueError("Limit must be between 1 and 20000.")

    if product_id is not None and product_id <= 0:
        raise ValueError("Product ID must be a positive integer.")

    # Fetch the latest movements that will be analyzed.
    recent_statement = (
        select(InventoryMovement, Product.name, Product.sku)
        .join(Product, Product.id == InventoryMovement.product_id)
        .order_by(
            InventoryMovement.created_at.desc(),
            InventoryMovement.id.desc(),
        )
        .limit(limit)
    )

    if product_id is not None:
        recent_statement = recent_statement.where(
            InventoryMovement.product_id == product_id
        )

    recent_rows = session.execute(recent_statement).all()

    # Restore chronological order for anomaly detection.
    recent_rows = sorted(
        recent_rows,
        key=lambda row: (
            row[0].product_id,
            row[0].created_at is not None,
            row[0].created_at,
            row[0].id,
        ),
    )

    # Collect the product IDs represented in the recent activity.
    recent_product_ids = {
        row[0].product_id for row in recent_rows
    }

    # Fetch older movements to provide historical context.
    history_rows = []

    if recent_product_ids:
        history_statement = (
            select(InventoryMovement, Product.name, Product.sku)
            .join(Product, Product.id == InventoryMovement.product_id)
            .where(
                InventoryMovement.product_id.in_(recent_product_ids)
            )
            .order_by(
                InventoryMovement.product_id,
                InventoryMovement.created_at,
                InventoryMovement.id,
            )
        )

        history_rows = session.execute(history_statement).all()

    # Separate historical movements from the movements being analyzed.
    recent_ids = {row[0].id for row in recent_rows}

    history_by_product = defaultdict(list)

    for movement, product_name, sku in history_rows:
        if movement.id not in recent_ids:
            history_by_product[movement.product_id].append(
                {
                    "movement": movement,
                    "product_name": product_name,
                    "sku": sku,
                }
            )

    # Build chronological analysis lists with older context first.
    movements_by_product = defaultdict(list)

    for movement, product_name, sku in recent_rows:
        current_id = movement.product_id

        if current_id not in movements_by_product:
            movements_by_product[current_id].extend(
                history_by_product[current_id]
            )

        movements_by_product[current_id].append(
            {
                "movement": movement,
                "product_name": product_name,
                "sku": sku,
                "is_recent": True,
            }
        )

    # Mark historical entries explicitly.
    for entries in movements_by_product.values():
        for entry in entries:
            entry.setdefault("is_recent", False)

    anomalies = []
    products_checked = 0
    low_confidence_products = 0

    for current_product_id, entries in movements_by_product.items():
        products_checked += 1

        product_name = entries[0]["product_name"]
        sku = entries[0]["sku"]

       # Separate historical movements from recent movements being analyzed.
        historical_quantities = [
            _movement_quantity(entry["movement"])
            for entry in entries
            if not entry["is_recent"]
        ]

        recent_entries = [
            entry for entry in entries
            if entry["is_recent"]
        ]

        history_is_sufficient = (
            len(historical_quantities) >= MIN_HISTORY_MOVEMENTS
        )

        if not history_is_sufficient:
            low_confidence_products += 1

        # Use historical records to establish the baseline.
        quantities = historical_quantities + [
            _movement_quantity(entry["movement"])
            for entry in recent_entries
        ]

        for index, entry in enumerate(entries):
            if not entry["is_recent"]:
                continue
            movement = entry["movement"]
            quantity = quantities[index]
            movement_type = (movement.movement_type or "").upper()

            # Flag manual adjustments requiring review.
            if movement_type == "ADJUSTMENT":
                reason = (movement.reason or "").strip()

                if not reason:
                    anomalies.append(
                        {
                            "code": "ADJUSTMENT_MISSING_REASON",
                            "severity": "MEDIUM",
                            "product_id": current_product_id,
                            "product_name": product_name,
                            "sku": sku,
                            "movement_id": movement.id,
                            "movement_type": movement_type,
                            "quantity_delta": str(
                                movement.quantity_delta
                            ),
                            "created_at": movement.created_at.isoformat()
                            if movement.created_at
                            else None,
                            "confidence": "HIGH",
                            "message": (
                                "Manual stock adjustment has no recorded "
                                "reason."
                            ),
                        }
                    )

            # Compare each movement against earlier movements only.
            previous_quantities = historical_quantities + [
                _movement_quantity(item["movement"])
                for item in entries
                if item["is_recent"]
                and (
                    item["movement"].created_at,
                    item["movement"].id,
                )
                < (
                    movement.created_at,
                    movement.id,
                )
            ]

            if len(previous_quantities) >= MIN_HISTORY_MOVEMENTS:
                baseline = median(previous_quantities)

                threshold = max(
                    LARGE_MOVEMENT_MIN_QUANTITY,
                    baseline * LARGE_MOVEMENT_MULTIPLIER,
                )

                if quantity >= threshold:
                    anomalies.append(
                        {
                            "code": "UNUSUALLY_LARGE_MOVEMENT",
                            "severity": _severity(quantity, baseline),
                            "product_id": current_product_id,
                            "product_name": product_name,
                            "sku": sku,
                            "movement_id": movement.id,
                            "movement_type": movement_type,
                            "quantity_delta": str(
                                movement.quantity_delta
                            ),
                            "baseline_quantity": str(baseline),
                            "created_at": movement.created_at.isoformat()
                            if movement.created_at
                            else None,
                            "confidence": "MEDIUM",
                            "message": (
                                f"Movement quantity {quantity} is unusually "
                                f"large compared with the historical median "
                                f"of {baseline}."
                            ),
                        }
                    )
            elif quantity >= LARGE_MOVEMENT_MIN_QUANTITY:
                anomalies.append(
                    {
                        "code": "LARGE_MOVEMENT_LOW_HISTORY",
                        "severity": "REVIEW",
                        "product_id": current_product_id,
                        "product_name": product_name,
                        "sku": sku,
                        "movement_id": movement.id,
                        "movement_type": movement_type,
                        "quantity_delta": str(movement.quantity_delta),
                        "created_at": movement.created_at.isoformat()
                        if movement.created_at
                        else None,
                        "confidence": "LOW",
                        "message": (
                            "A relatively large movement was recorded, "
                            "but there is insufficient history to establish "
                            "a reliable product-specific baseline."
                        ),
                    }
                )

        # Detect rapid repeated movements.
        recent_entries = [
            entry for entry in entries
            if entry["is_recent"]
        ]

        timestamps = [
            entry["movement"].created_at
            for entry in recent_entries
        ]

        for index, current_time in enumerate(timestamps):
            if current_time is None:
                continue

            start_index = index

            while start_index > 0:
                previous_time = timestamps[start_index - 1]

                if previous_time is None:
                    break

                elapsed_seconds = (
                    current_time - previous_time
                ).total_seconds()

                if elapsed_seconds > RAPID_MOVEMENT_WINDOW_MINUTES * 60:
                    break

                start_index -= 1

            movement_count = index - start_index + 1

            if movement_count >= RAPID_MOVEMENT_THRESHOLD:
                movement = recent_entries[index]["movement"]

                anomalies.append(
                    {
                        "code": "RAPID_REPEATED_MOVEMENTS",
                        "severity": "MEDIUM",
                        "product_id": current_product_id,
                        "product_name": product_name,
                        "sku": sku,
                        "movement_id": movement.id,
                        "movement_type": movement.movement_type,
                        "quantity_delta": str(movement.quantity_delta),
                        "created_at": current_time.isoformat(),
                        "confidence": "MEDIUM",
                        "message": (
                            f"{movement_count} or more movements occurred "
                            f"within approximately "
                            f"{RAPID_MOVEMENT_WINDOW_MINUTES} minutes."
                        ),
                    }
                )
                break

    return {
        "ok": len(anomalies) == 0,
        "products_checked": products_checked,
        "movements_checked": len(recent_rows),
        "low_confidence_products": low_confidence_products,
        "anomaly_count": len(anomalies),
        "anomalies": anomalies,
        "read_only": True,
    }