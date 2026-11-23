"""Sales-history quality checks for Inventra 2.0.

This service does not train models or mutate the database. It evaluates recorded
completed sales and inventory-movement evidence before forecasting.

Important:
- A calendar day with no completed sales is reported as a zero-recorded-sales day.
  It is NOT proof of zero customer demand.
- InventoryMovement can identify stockout events when balance_after <= 0, but
  without continuous inventory snapshots it cannot prove the full duration of
  a stockout.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Any

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from models.inventory import InventoryMovement
from models.product import Product
from models.sales import Sale, SaleItem
from collections import defaultdict

@dataclass(frozen=True)
class SalesHistoryQuality:
    product_id: int
    product_name: str
    sku: str
    start_date: str
    end_date: str
    calendar_days: int
    days_with_recorded_sales: int
    zero_recorded_sales_days: int
    positive_sales_days: int
    total_units_sold: float
    average_units_per_calendar_day: float
    average_units_per_positive_sales_day: float
    positive_sales_day_rate: float
    missing_calendar_days: int
    invalid_sales_rows: int
    stockout_event_count: int
    stockout_event_dates: list[str]
    quality_level: str
    forecast_recommendation: str
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _as_date(value: date | datetime | str | None, default: date) -> date:
    if value is None:
        return default
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value))


def assess_sales_history_quality(
    session: Session,
    product_id: int,
    lookback_days: int = 180,
    end_date: date | datetime | str | None = None,
) -> SalesHistoryQuality:
    """Assess recorded demand quality for one product over a calendar window.

    `missing_calendar_days` means days without a completed-sale record. This is
    intentionally not called missing data, because a sales-only database cannot
    determine whether no sale or a missing transaction occurred.
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be at least 1")

    end = _as_date(end_date, date.today())
    start = end - timedelta(days=lookback_days - 1)

    product = session.scalar(
        select(Product).where(Product.id == product_id, Product.is_active.is_(True))
    )
    if product is None:
        raise ValueError(f"Active product with id {product_id} was not found.")

    # Do not count calendar days before a product existed as zero-sales days.
    created_at = getattr(product, "created_at", None)
    if isinstance(created_at, datetime):
        created_date = created_at.date()
    elif isinstance(created_at, date):
        created_date = created_at
    else:
        created_date = None
    if created_date is not None and start < created_date <= end:
        start = created_date

    start_dt = datetime.combine(start, datetime.min.time())
    end_exclusive = datetime.combine(end + timedelta(days=1), datetime.min.time())

    rows = session.execute(
        select(
            func.date(Sale.created_at).label("sale_date"),
            func.sum(SaleItem.quantity).label("units_sold"),
            func.count(SaleItem.id).label("line_count"),
        )
        .join(SaleItem, SaleItem.sale_id == Sale.id)
        .where(
            SaleItem.product_id == product_id,
            Sale.status == "COMPLETED",
            Sale.created_at >= start_dt,
            Sale.created_at < end_exclusive,
        )
        .group_by(func.date(Sale.created_at))
        .order_by(func.date(Sale.created_at))
    ).all()

    daily = pd.DataFrame(
        [(str(r.sale_date), float(r.units_sold or 0), int(r.line_count or 0)) for r in rows],
        columns=["date", "units_sold", "line_count"],
    )
    calendar = pd.date_range(start=start, end=end, freq="D")
    if daily.empty:
        daily_series = pd.Series(0.0, index=calendar)
    else:
        daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
        daily["units_sold"] = pd.to_numeric(daily["units_sold"], errors="coerce")
        invalid_sales_rows = int(
            (daily["units_sold"].isna() | (daily["units_sold"] < 0)).sum()
        )
        daily = daily.dropna(subset=["date", "units_sold"])
        daily = daily[daily["units_sold"] >= 0]

        if daily.empty:
            invalid_sales_rows = 0
            daily_series = pd.Series(0.0, index=calendar)
        else:
            daily_series = (
                daily.groupby("date")["units_sold"]
                .sum()
                .reindex(calendar, fill_value=0.0)
            )
    if daily.empty:
        invalid_sales_rows = 0
    # Keep zero-recorded-sales separate from actual demand conclusions.
    positive_days = int((daily_series > 0).sum())
    days_with_sales = int(daily_series.index.isin(
        pd.to_datetime([r.sale_date for r in rows], errors="coerce")
    ).sum()) if rows else 0
    zero_days = int(len(calendar) - positive_days)
    total_units = float(daily_series.sum())
    positive_values = daily_series[daily_series > 0]
    avg_calendar = total_units / len(calendar) if len(calendar) else 0.0
    avg_positive = float(positive_values.mean()) if not positive_values.empty else 0.0
    positive_rate = positive_days / len(calendar) if len(calendar) else 0.0

    movement_rows = session.execute(
        select(InventoryMovement.created_at, InventoryMovement.balance_after)
        .where(
            InventoryMovement.product_id == product_id,
            InventoryMovement.created_at >= start_dt,
            InventoryMovement.created_at < end_exclusive,
            InventoryMovement.balance_after <= 0,
        )
        .order_by(InventoryMovement.created_at)
    ).all()
    stockout_dates = sorted({
        (r.created_at.date() if isinstance(r.created_at, datetime)
         else pd.to_datetime(r.created_at).date()).isoformat()
        for r in movement_rows
    })

    warnings: list[str] = []
    if positive_days == 0:
        warnings.append("No positive completed-sales days were recorded in this window.")
    elif positive_rate < 0.10:
        warnings.append("Recorded sales are highly intermittent: fewer than 10% of days had sales.")
    elif positive_rate < 0.25:
        warnings.append("Recorded sales are intermittent: fewer than 25% of days had sales.")
    if stockout_dates:
        warnings.append(
            "Inventory movements reached zero or below on one or more dates; "
            "sales may be constrained by stock availability."
        )
    warnings.append(
        "Days without a completed-sale record are not proof of zero demand or missing data."
    )
    if not rows:
        level = "INSUFFICIENT"
        recommendation = "Do not rely on a demand-based forecast; record actual sales and inventory availability first."
    elif positive_days < 5:
        level = "LOW"
        recommendation = "Use a cautious baseline only; require manual review before demand-based replenishment."
    elif positive_rate < 0.10 or stockout_dates:
        level = "LOW"
        recommendation = "Forecast may be biased by intermittent sales or stockouts; review before replenishment."
    elif positive_days < 20:
        level = "MODERATE"
        recommendation = "A baseline forecast may be shown with a data-quality warning; validate before ordering."
    else:
        level = "USABLE"
        recommendation = "History is usable for baseline forecasting, but forecast error must still be evaluated."

    return SalesHistoryQuality(
        product_id=product.id,
        product_name=product.name,
        sku=product.sku,
        start_date=start.isoformat(),
        end_date=end.isoformat(),
        calendar_days=len(calendar),
        days_with_recorded_sales=days_with_sales,
        zero_recorded_sales_days=zero_days,
        positive_sales_days=positive_days,
        total_units_sold=round(total_units, 3),
        average_units_per_calendar_day=round(avg_calendar, 4),
        average_units_per_positive_sales_day=round(avg_positive, 4),
        positive_sales_day_rate=round(positive_rate, 4),
        missing_calendar_days=zero_days,
        invalid_sales_rows=locals().get("invalid_sales_rows", 0),
        stockout_event_count=len(stockout_dates),
        stockout_event_dates=stockout_dates,
        quality_level=level,
        forecast_recommendation=recommendation,
        warnings=warnings,
    )


def assess_all_active_products(
    session: Session,
    lookback_days: int = 180,
    end_date: date | datetime | str | None = None,
) -> list[SalesHistoryQuality]:
    """Assess every active product, ordered by product name."""
    product_ids = session.scalars(
        select(Product.id).where(Product.is_active.is_(True)).order_by(Product.name)
    ).all()
    results = []
    for product_id in product_ids:
        results.append(
            assess_sales_history_quality(
                session=session,
                product_id=product_id,
                lookback_days=lookback_days,
                end_date=end_date,
            )
        )
    return results

def assess_all_active_products_batched(
    session: Session,
    lookback_days: int = 180,
    end_date: date | datetime | str | None = None,
) -> list[SalesHistoryQuality]:
    """
    Assess all active products using batched database queries.

    Executes:
        1. One query for active products.
        2. One query for completed sales grouped by product and date.
        3. One query for stockout movements grouped by product and date.

    Preserves the classification rules of assess_sales_history_quality().
    """
    if lookback_days < 1:
        raise ValueError("lookback_days must be at least 1")

    end = _as_date(end_date, date.today())
    global_start = end - timedelta(days=lookback_days - 1)

    # Query 1: Retrieve all active products.
    products = session.scalars(
        select(Product)
        .where(Product.is_active.is_(True))
        .order_by(Product.name)
    ).all()

    if not products:
        return []

    product_ids = [int(product.id) for product in products]

    # Query 2: Retrieve completed sales grouped by product and calendar day.
    start_dt = datetime.combine(global_start, datetime.min.time())
    end_exclusive = datetime.combine(
        end + timedelta(days=1),
        datetime.min.time(),
    )

    sales_rows = session.execute(
        select(
            SaleItem.product_id.label("product_id"),
            func.date(Sale.created_at).label("sale_date"),
            func.sum(SaleItem.quantity).label("units_sold"),
            func.count(SaleItem.id).label("line_count"),
        )
        .join(Sale, Sale.id == SaleItem.sale_id)
        .where(
            SaleItem.product_id.in_(product_ids),
            Sale.status == "COMPLETED",
            Sale.created_at >= start_dt,
            Sale.created_at < end_exclusive,
        )
        .group_by(
            SaleItem.product_id,
            func.date(Sale.created_at),
        )
        .order_by(
            SaleItem.product_id,
            func.date(Sale.created_at),
        )
    ).all()

    sales_by_product = defaultdict(list)

    for row in sales_rows:
        sales_by_product[int(row.product_id)].append(
            (
                str(row.sale_date),
                float(row.units_sold or 0),
                int(row.line_count or 0),
            )
        )

    # Query 3: Retrieve stockout event dates for all products.
    movement_rows = session.execute(
        select(
            InventoryMovement.product_id.label("product_id"),
            func.date(InventoryMovement.created_at).label("movement_date"),
        )
        .where(
            InventoryMovement.product_id.in_(product_ids),
            InventoryMovement.created_at >= start_dt,
            InventoryMovement.created_at < end_exclusive,
            InventoryMovement.balance_after <= 0,
        )
        .group_by(
            InventoryMovement.product_id,
            func.date(InventoryMovement.created_at),
        )
        .order_by(
            InventoryMovement.product_id,
            func.date(InventoryMovement.created_at),
        )
    ).all()

    stockouts_by_product = defaultdict(list)

    for row in movement_rows:
        stockouts_by_product[int(row.product_id)].append(
            str(row.movement_date)
        )

    results = []

    for product in products:
        product_id = int(product.id)

        # Do not count days before product creation.
        created_at = getattr(product, "created_at", None)

        if isinstance(created_at, datetime):
            created_date = created_at.date()
        elif isinstance(created_at, date):
            created_date = created_at
        else:
            created_date = None

        start = global_start

        if created_date is not None and start < created_date <= end:
            start = created_date

        calendar = pd.date_range(start=start, end=end, freq="D")

        product_sales = [
            row
            for row in sales_by_product.get(product_id, [])
            if start.isoformat() <= row[0] <= end.isoformat()
        ]
        daily = pd.DataFrame(
            product_sales,
            columns=["date", "units_sold", "line_count"],
        )

        invalid_sales_rows = 0

        if daily.empty:
            daily_series = pd.Series(0.0, index=calendar)
        else:
            daily["date"] = pd.to_datetime(
                daily["date"],
                errors="coerce",
            )
            daily["units_sold"] = pd.to_numeric(
                daily["units_sold"],
                errors="coerce",
            )

            invalid_sales_rows = int(
                (
                    daily["units_sold"].isna()
                    | (daily["units_sold"] < 0)
                ).sum()
            )

            daily = daily.dropna(
                subset=["date", "units_sold"]
            )
            daily = daily[daily["units_sold"] >= 0]

            daily_series = (
                daily.groupby("date")["units_sold"]
                .sum()
                .reindex(calendar, fill_value=0.0)
            )

        valid_sale_dates = pd.to_datetime(
            [row[0] for row in product_sales],
            errors="coerce",
        )

        valid_sale_dates = valid_sale_dates[
            ~pd.isna(valid_sale_dates)
        ]

        valid_sale_dates = valid_sale_dates[
            (valid_sale_dates >= pd.Timestamp(start))
            & (valid_sale_dates <= pd.Timestamp(end))
        ]

        days_with_sales = int(
            daily_series.index.isin(valid_sale_dates).sum()
        )

        positive_days = int((daily_series > 0).sum())
        zero_days = int(len(calendar) - positive_days)

        total_units = float(daily_series.sum())

        positive_values = daily_series[daily_series > 0]

        avg_calendar = (
            total_units / len(calendar)
            if len(calendar)
            else 0.0
        )

        avg_positive = (
            float(positive_values.mean())
            if not positive_values.empty
            else 0.0
        )

        positive_rate = (
            positive_days / len(calendar)
            if len(calendar)
            else 0.0
        )

        stockout_dates = sorted(
            {
                movement_date
                for movement_date in stockouts_by_product.get(product_id, [])
                if start.isoformat() <= movement_date <= end.isoformat()
            }
        )

        # Preserve existing warning rules.
        warnings = []

        if positive_days == 0:
            warnings.append(
                "No positive completed-sales days were recorded in this window."
            )
        elif positive_rate < 0.10:
            warnings.append(
                "Recorded sales are highly intermittent: "
                "fewer than 10% of days had sales."
            )
        elif positive_rate < 0.25:
            warnings.append(
                "Recorded sales are intermittent: "
                "fewer than 25% of days had sales."
            )

        if stockout_dates:
            warnings.append(
                "Inventory movements reached zero or below on one or more dates; "
                "sales may be constrained by stock availability."
            )

        warnings.append(
            "Days without a completed-sale record are not proof "
            "of zero demand or missing data."
        )

        # Preserve existing quality classification thresholds.
        if not product_sales:
            level = "INSUFFICIENT"
            recommendation = (
                "Do not rely on a demand-based forecast; "
                "record actual sales and inventory availability first."
            )
        elif positive_days < 5:
            level = "LOW"
            recommendation = (
                "Use a cautious baseline only; require manual review "
                "before demand-based replenishment."
            )
        elif positive_rate < 0.10 or stockout_dates:
            level = "LOW"
            recommendation = (
                "Forecast may be biased by intermittent sales or stockouts; "
                "review before replenishment."
            )
        elif positive_days < 20:
            level = "MODERATE"
            recommendation = (
                "A baseline forecast may be shown with a data-quality warning; "
                "validate before ordering."
            )
        else:
            level = "USABLE"
            recommendation = (
                "History is usable for baseline forecasting, "
                "but forecast error must still be evaluated."
            )

        results.append(
            SalesHistoryQuality(
                product_id=product_id,
                product_name=product.name,
                sku=product.sku,
                start_date=start.isoformat(),
                end_date=end.isoformat(),
                calendar_days=len(calendar),
                days_with_recorded_sales=days_with_sales,
                zero_recorded_sales_days=zero_days,
                positive_sales_days=positive_days,
                total_units_sold=round(total_units, 3),
                average_units_per_calendar_day=round(avg_calendar, 4),
                average_units_per_positive_sales_day=round(avg_positive, 4),
                positive_sales_day_rate=round(positive_rate, 4),
                missing_calendar_days=zero_days,
                invalid_sales_rows=invalid_sales_rows,
                stockout_event_count=len(stockout_dates),
                stockout_event_dates=stockout_dates,
                quality_level=level,
                forecast_recommendation=recommendation,
                warnings=warnings,
            )
        )

    return results