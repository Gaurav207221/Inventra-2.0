"""Production-oriented demand forecasting for Inventra 2.0.

Models are compared with chronological walk-forward evaluation. Sparse/intermittent
series use transparent baselines and are explicitly marked as low-confidence.
This module never reads or writes synthetic demo data; callers pass the sales
DataFrame or request completed sales through get_daily_sales().
"""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from models.product import Product
from models.sales import Sale, SaleItem

MIN_TRAINING_DAYS = 21
MAX_HORIZON_DAYS = 90
FEATURE_COLUMNS = [
    "day_of_week", "day_of_month", "month",
    "lag_1", "lag_7", "lag_14",
    "mean_3", "mean_7", "std_7",
]


def get_products_for_forecasting(session: Session) -> list[Product]:
    statement = (
        select(Product)
        .where(Product.is_active.is_(True))
        .order_by(Product.name)
    )
    return list(session.scalars(statement).all())


def get_daily_sales(
    session: Session,
    product_id: int,
    start_date: date | None = None,
) -> pd.DataFrame:
    """Aggregate completed sale line-items into a continuous daily series."""
    today = date.today()
    start_date = start_date or (today - timedelta(days=179))
    statement = (
        select(
            func.date(Sale.created_at).label("sale_date"),
            func.sum(SaleItem.quantity).label("quantity"),
        )
        .join(SaleItem, SaleItem.sale_id == Sale.id)
        .where(
            SaleItem.product_id == product_id,
            Sale.status == "COMPLETED",
            func.date(Sale.created_at) >= start_date.isoformat(),
            func.date(Sale.created_at) <= today.isoformat(),
        )
        .group_by(func.date(Sale.created_at))
        .order_by(func.date(Sale.created_at))
    )
    rows = session.execute(statement).all()
    if not rows:
        return pd.DataFrame({
            "date": pd.Series(dtype="datetime64[ns]"),
            "quantity": pd.Series(dtype="float64"),
        })

    observed = pd.DataFrame({
        "date": pd.to_datetime([row.sale_date for row in rows]),
        "quantity": [float(row.quantity or 0) for row in rows],
    })
    observed = observed.groupby("date", as_index=False)["quantity"].sum()
    calendar = pd.date_range(start=start_date, end=today, freq="D")
    result = (
        observed.set_index("date")
        .reindex(calendar, fill_value=0)
        .rename_axis("date")
        .reset_index()
    )
    result["quantity"] = pd.to_numeric(result["quantity"], errors="coerce").fillna(0).clip(lower=0)
    return result

def get_daily_sales_for_products(
    session: Session,
    start_dates: dict[int, date],
) -> dict[int, pd.DataFrame]:
    """Retrieve continuous daily sales series for multiple products in one query."""
    if not start_dates:
        return {}

    today = date.today()
    product_ids = list(start_dates.keys())
    earliest_start = min(start_dates.values())

    statement = (
        select(
            SaleItem.product_id.label("product_id"),
            func.date(Sale.created_at).label("sale_date"),
            func.sum(SaleItem.quantity).label("quantity"),
        )
        .join(SaleItem, SaleItem.sale_id == Sale.id)
        .where(
            SaleItem.product_id.in_(product_ids),
            Sale.status == "COMPLETED",
            func.date(Sale.created_at) >= earliest_start.isoformat(),
            func.date(Sale.created_at) <= today.isoformat(),
        )
        .group_by(
            SaleItem.product_id,
            func.date(Sale.created_at),
        )
        .order_by(
            SaleItem.product_id,
            func.date(Sale.created_at),
        )
    )

    rows = session.execute(statement).all()

    sales_by_product = {}

    for row in rows:
        sales_by_product.setdefault(int(row.product_id), []).append(
            {
                "date": pd.Timestamp(row.sale_date),
                "quantity": float(row.quantity or 0),
            }
        )

    results = {}

    for product_id, start_date in start_dates.items():
        observed = pd.DataFrame(
            sales_by_product.get(product_id, []),
            columns=["date", "quantity"],
        )

        calendar = pd.date_range(start=start_date, end=today, freq="D")

        if observed.empty:
            result = pd.DataFrame({
                "date": pd.Series(dtype="datetime64[ns]"),
                "quantity": pd.Series(dtype="float64"),
            })
        else:
            observed["date"] = pd.to_datetime(observed["date"])

            result = (
                observed.groupby("date")["quantity"]
                .sum()
                .reindex(calendar, fill_value=0)
                .rename_axis("date")
                .reset_index()
            )

            result["quantity"] = (
                pd.to_numeric(result["quantity"], errors="coerce")
                .fillna(0)
                .clip(lower=0)
            )

        results[int(product_id)] = result

    return results

def _clean_series(sales: pd.DataFrame) -> pd.DataFrame:
    """Return a continuous daily series and retain invalid-observation metadata.

    Invalid rows are excluded from numeric aggregation, but their presence is
    recorded in ``DataFrame.attrs`` so callers can fail closed rather than
    treating the reindexed zero as a confirmed zero-sales observation.
    """
    if sales is None or not isinstance(sales, pd.DataFrame) or sales.empty:
        result = pd.DataFrame(columns=["date", "quantity"])
        result.attrs["invalid_observation_count"] = 0
        result.attrs["invalid_observation_dates"] = []
        return result

    missing = {"date", "quantity"} - set(sales.columns)
    if missing:
        raise ValueError(f"Sales data is missing required columns: {', '.join(sorted(missing))}")

    data = sales[["date", "quantity"]].copy()
    parsed_dates = pd.to_datetime(data["date"], errors="coerce", format="mixed")
    numeric_quantity = pd.to_numeric(data["quantity"], errors="coerce")
    quantity_array = numeric_quantity.to_numpy(dtype=float, na_value=np.nan)
    valid_date = parsed_dates.notna()
    valid_quantity = numeric_quantity.notna() & np.isfinite(quantity_array)
    valid_rows = valid_date & valid_quantity
    invalid_count = int((~valid_rows).sum())
    invalid_dates = sorted({
        pd.Timestamp(value).normalize().isoformat()
        for value in parsed_dates[valid_date & ~valid_quantity]
    })

    data = pd.DataFrame({
        "date": parsed_dates[valid_rows].dt.normalize(),
        "quantity": numeric_quantity[valid_rows].astype(float),
    })
    data["quantity"] = data["quantity"].clip(lower=0)
    data = data.groupby("date", as_index=False)["quantity"].sum().sort_values("date")

    # Grouping large finite quantities can overflow. Mark those dates invalid.
    finite_group = np.isfinite(data["quantity"].to_numpy(dtype=float))
    overflow_dates = data.loc[~finite_group, "date"]
    if not overflow_dates.empty:
        invalid_count += int(len(overflow_dates))
        invalid_dates.extend(pd.Timestamp(value).normalize().isoformat() for value in overflow_dates)
        data = data.loc[finite_group].copy()

    if data.empty:
        result = pd.DataFrame(columns=["date", "quantity"])
    else:
        calendar = pd.date_range(data["date"].min(), data["date"].max(), freq="D")
        result = (
            data.set_index("date")["quantity"]
            .reindex(calendar, fill_value=0)
            .rename_axis("date")
            .reset_index()
        )

    result.attrs["invalid_observation_count"] = invalid_count
    result.attrs["invalid_observation_dates"] = sorted(set(invalid_dates))
    return result


def create_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe lag and calendar features."""
    data = _clean_series(sales)
    if data.empty or data.attrs.get("invalid_observation_count", 0) > 0:
        # Do not train features on values that were invalid and reindexed as zero.
        return pd.DataFrame(columns=["date", "quantity", *FEATURE_COLUMNS])
    dates = data["date"]
    qty = data["quantity"].astype(float)
    data["day_of_week"] = dates.dt.dayofweek
    data["day_of_month"] = dates.dt.day
    data["month"] = dates.dt.month
    data["lag_1"] = qty.shift(1)
    data["lag_7"] = qty.shift(7)
    data["lag_14"] = qty.shift(14)
    data["mean_3"] = qty.shift(1).rolling(3, min_periods=3).mean()
    data["mean_7"] = qty.shift(1).rolling(7, min_periods=7).mean()
    data["std_7"] = qty.shift(1).rolling(7, min_periods=7).std().fillna(0)
    return data.dropna(subset=["lag_1", "lag_7", "lag_14", "mean_3", "mean_7"]).reset_index(drop=True)


def _calculate_metrics(actual: Any, predicted: Any) -> dict[str, float | None]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if len(actual) == 0 or len(actual) != len(predicted):
        return {"mae": None, "rmse": None, "mape": None, "wape": None}
    # Demand and predictions must be finite and non-negative before scoring.
    if (
        not np.isfinite(actual).all()
        or not np.isfinite(predicted).all()
        or (actual < 0).any()
        or (predicted < 0).any()
    ):
        return {"mae": None, "rmse": None, "mape": None, "wape": None}
    errors = np.abs(actual - predicted)
    mae = float(errors.mean())
    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    nonzero = actual > 0
    mape = float(np.mean(errors[nonzero] / actual[nonzero]) * 100) if nonzero.any() else None
    total_actual = float(np.abs(actual).sum())
    wape = float(errors.sum() / total_actual * 100) if total_actual > 0 else None
    return {"mae": mae, "rmse": rmse, "mape": mape, "wape": wape}


def _baseline_prediction(history: list[float], model_name: str, future_date: pd.Timestamp) -> float:
    values = np.asarray(history, dtype=float)
    if not len(values):
        return 0.0
    if model_name == "7-Day Moving Average":
        return float(np.mean(values[-min(7, len(values)):]))
    if model_name == "Seasonal Naive (7-day)":
        return float(values[-7]) if len(values) >= 7 else float(np.mean(values))
    if model_name == "Historical Mean":
        return float(np.mean(values))
    if model_name == "Same Weekday Mean":
        # Use past observations with the target weekday; fall back to all-history mean.
        return float(np.mean(values[-7::7])) if len(values) >= 7 else float(np.mean(values))
    raise ValueError(f"Unknown baseline model: {model_name}")

def _walk_forward_evaluate(
    history: pd.DataFrame,
    model_name: str,
    test_days: int,
) -> dict | None:
    """
    Chronological one-step-ahead evaluation.
    ML models are trained once using the training window.
    Actual observations are subsequently used for lag features.
    No future observations are used during model training.
    """
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    values = history["quantity"].astype(float).to_numpy()
    dates = pd.to_datetime(history["date"])

    n = len(values)
    test_days = min(test_days, max(1, n - 28))
    split = n - test_days

    if split < 28:
        return None

    actual = []
    predicted = []
    test_dates = []

    known = list(values[:split])

    model = None

    # Train ML models only once.
    if model_name in ("Gradient Boosting", "Random Forest"):

        train_df = history.iloc[:split].copy()
        train_features = create_features(train_df)

        if len(train_features) < MIN_TRAINING_DAYS:
            return None

        X_train = train_features[FEATURE_COLUMNS]
        y_train = train_features["quantity"]

        if model_name == "Gradient Boosting":
            model = GradientBoostingRegressor(
                n_estimators=100,
                learning_rate=0.04,
                max_depth=2,
                loss="squared_error",
                random_state=42,
            )

        else:
            model = RandomForestRegressor(
                n_estimators=250,
                max_depth=6,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=1,
            )

        model.fit(X_train, y_train)

    # Evaluate using actual historical observations for lag features.
    for idx in range(split, n):

        target_date = pd.Timestamp(dates.iloc[idx])

        if model is None:

            pred = _baseline_prediction(
                known,
                model_name,
                target_date,
            )

        else:

            row = pd.DataFrame([{
                "day_of_week": target_date.dayofweek,
                "day_of_month": target_date.day,
                "month": target_date.month,
                "lag_1": known[-1],
                "lag_7": known[-7],
                "lag_14": known[-14],
                "mean_3": float(np.mean(known[-3:])),
                "mean_7": float(np.mean(known[-7:])),
                "std_7": (
                    float(np.std(known[-7:], ddof=1))
                    if len(known[-7:]) > 1
                    else 0.0
                ),
            }])

            pred = float(
                model.predict(row[FEATURE_COLUMNS])[0]
            )

        pred = max(0.0, float(pred))

        actual.append(float(values[idx]))
        predicted.append(pred)
        test_dates.append(target_date)

        # Only actual observations are added to evaluation history.
        known.append(float(values[idx]))

    return {
        "actual": np.asarray(actual),
        "predicted": np.asarray(predicted),
        "dates": pd.DatetimeIndex(test_dates),
        "metrics": _calculate_metrics(actual, predicted),
    }

def _forecast_future(history: pd.DataFrame, model_name: str, horizon: int) -> pd.DataFrame:
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    values = history["quantity"].astype(float).tolist()
    last_date = pd.Timestamp(history["date"].max())
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")

    if model_name not in ("Gradient Boosting", "Random Forest"):
        predictions = []
        working = values.copy()
        for future_date in future_dates:
            pred = max(0.0, _baseline_prediction(working, model_name, future_date))
            predictions.append(pred)
            working.append(pred)
        return pd.DataFrame({"date": future_dates, "predicted_demand": predictions})

    train_features = create_features(history)
    if len(train_features) < MIN_TRAINING_DAYS:
        # Avoid fitting an ML model on too little effective history.
        return _forecast_future(history, "7-Day Moving Average", horizon)

    if model_name == "Gradient Boosting":
        model = GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.04, max_depth=2,
            loss="squared_error", random_state=42,
        )
    else:
        model = RandomForestRegressor(
            n_estimators=250, max_depth=6, min_samples_leaf=3,
            random_state=42, n_jobs=1,
        )
    model.fit(train_features[FEATURE_COLUMNS], train_features["quantity"])

    working = values.copy()
    predictions = []
    for future_date in future_dates:
        row = pd.DataFrame([{
            "day_of_week": future_date.dayofweek,
            "day_of_month": future_date.day,
            "month": future_date.month,
            "lag_1": working[-1],
            "lag_7": working[-7],
            "lag_14": working[-14],
            "mean_3": float(np.mean(working[-3:])),
            "mean_7": float(np.mean(working[-7:])),
            "std_7": float(np.std(working[-7:], ddof=1)) if len(working[-7:]) > 1 else 0.0,
        }])
        pred = max(0.0, float(model.predict(row[FEATURE_COLUMNS])[0]))
        predictions.append(pred)
        working.append(pred)
    return pd.DataFrame({"date": future_dates, "predicted_demand": predictions})


def forecast_demand(sales: pd.DataFrame, horizon: int = 7) -> dict:
    """Select a candidate model using walk-forward error, then forecast future demand."""
    if not isinstance(horizon, int) or horizon < 1 or horizon > MAX_HORIZON_DAYS:
        raise ValueError(f"Forecast horizon must be an integer from 1 to {MAX_HORIZON_DAYS} days.")

    empty_forecast = pd.DataFrame(columns=["date", "predicted_demand"])
    try:
        history = _clean_series(sales)
    except ValueError:
        raise

    invalid_count = int(history.attrs.get("invalid_observation_count", 0))
    invalid_dates = list(history.attrs.get("invalid_observation_dates", []))
    if invalid_count > 0:
        return {
            "status": "invalid_history",
            "message": (
                f"Forecast withheld because {invalid_count} invalid sales-history observation(s) "
                "were found. Correct or verify the source data before forecasting."
            ),
            "forecast": empty_forecast,
            "metrics": None,
            "model_metrics": {},
            "baseline_metrics": {},
            "model_name": None,
            "history": history,
            "quality_status": "Unavailable",
            "quality_level": "red",
            "invalid_observation_count": invalid_count,
            "invalid_observation_dates": invalid_dates,
            "manual_review_required": True,
        }

    if history.empty:
        return {
            "status": "no_data",
            "message": "No completed sales were found. Record genuine sales before relying on demand forecasts.",
            "forecast": empty_forecast, "metrics": None, "model_metrics": {},
            "baseline_metrics": {}, "model_name": None, "history": history,
            "quality_status": "Unavailable", "quality_level": "red",
        }

    values = history["quantity"].to_numpy(dtype=float)
    positive_days = int((values > 0).sum())
    total_units = float(values.sum())
    active_days = len(values)
    occurrence = positive_days / active_days if active_days else 0.0

    if total_units <= 0:
        return {
            "status": "zero_history",
            "message": "No positive sales were recorded in this history window. Zero demand is not a validated purchasing forecast; verify data completeness and use minimum-stock rules.",
            "forecast": _forecast_future(history, "Historical Mean", horizon),
            "metrics": None, "model_metrics": {}, "baseline_metrics": {},
            "model_name": "Zero-Demand History", "history": history,
            "quality_status": "Unavailable", "quality_level": "red",
        }

    # Intermittent or sparse sales: transparent rate estimate with
    # chronological holdout evaluation.
    if positive_days < 8 or occurrence <= 0.20 or active_days < 35:
        rate = total_units / active_days

        forecast = pd.DataFrame({
            "date": pd.date_range(
                history["date"].max() + pd.Timedelta(days=1),
                periods=horizon,
                freq="D",
            ),
            "predicted_demand": [max(0.0, rate)] * horizon,
        })

        # Evaluate the same constant-rate method on unseen historical days.
        metrics = None
        test_days = min(28, max(7, int(round(active_days * 0.20))))

        if active_days >= 35:
            split = active_days - test_days
            training_values = values[:split]
            actual_values = values[split:]

            if len(training_values) >= 28 and len(actual_values) > 0:
                training_rate = float(np.mean(training_values))
                predicted_values = [max(0.0, training_rate)] * len(actual_values)

                metrics = _calculate_metrics(
                    actual_values,
                    predicted_values,
                )

        model_metrics = (
            {"Intermittent Demand Rate Baseline": metrics}
            if metrics is not None
            else {}
        )

        return {
            "status": "intermittent_baseline",
            "message": (
                f"Sparse/intermittent demand: {positive_days} positive-sales days across "
                f"{active_days} calendar days. Forecast uses observed units per calendar day; "
                "confidence is low and replenishment should also consider minimum stock."
            ),
            "forecast": forecast,
            "metrics": metrics,
            "model_metrics": model_metrics,
            "baseline_metrics": model_metrics.copy(),
            "model_name": "Intermittent Demand Rate Baseline",
            "history": history,
            "quality_status": "Low Confidence",
            "quality_level": "red",
            "positive_sales_days": positive_days,
            "history_days": active_days,
            "demand_occurrence_rate": occurrence,
        }

    candidate_names = [
        "7-Day Moving Average", "Seasonal Naive (7-day)",
        "Historical Mean", "Same Weekday Mean",
        "Gradient Boosting", "Random Forest",
    ]
    test_days = min(28, max(7, int(round(active_days * 0.20))))
    evaluated = {}
    for name in candidate_names:
        try:
            result = _walk_forward_evaluate(history, name, test_days)
            if result is not None:
                evaluated[name] = result["metrics"]
        except (ValueError, TypeError, ArithmeticError):
            continue

    # If metrics cannot be calculated, fall back transparently instead of failing.
    valid = {
        name: metrics for name, metrics in evaluated.items()
        if (
            metrics.get("wape") is not None
            and metrics.get("mae") is not None
            and np.isfinite(metrics["wape"])
            and np.isfinite(metrics["mae"])
            and metrics["wape"] >= 0
            and metrics["mae"] >= 0
        )
    }
    if not valid:
        model_name = "7-Day Moving Average"
        metrics = None
        status = "baseline"
        quality_status, quality_level = "Low Confidence", "red"
        message = "Model evaluation was unavailable; using a transparent 7-day moving-average baseline."
    else:
        best_baseline = min(
            (
                name for name in valid
                if name not in ("Gradient Boosting", "Random Forest")
            ),
            key=lambda name: (valid[name]["wape"], valid[name]["mae"]),
            default=None,
        )

        best_model = min(
            valid,
            key=lambda name: (valid[name]["wape"], valid[name]["mae"]),
        )

        # Prefer the simpler baseline when ML does not improve WAPE.
        if (
            best_baseline is not None
            and best_model in ("Gradient Boosting", "Random Forest")
            and valid[best_model]["wape"] >= valid[best_baseline]["wape"]
        ):
            model_name = best_baseline
        else:
            model_name = best_model

        metrics = valid[model_name]
        status = "success"
        wape = metrics["wape"]
        if wape < 30:
            quality_status, quality_level = "Good", "green"
        elif wape < 60:
            quality_status, quality_level = "Moderate", "yellow"
        else:
            quality_status, quality_level = "Low Confidence", "red"
        message = (
            f"Selected {model_name} using chronological walk-forward evaluation. "
            f"Validation WAPE: {wape:.1f}%. This is a historical test result, not a guarantee."
        )

    forecast = _forecast_future(history, model_name, horizon)
    return {
        "status": status, "message": message, "forecast": forecast,
        "metrics": metrics, "model_metrics": evaluated,
        "baseline_metrics": {k: v for k, v in evaluated.items() if "Gradient" not in k and "Random Forest" not in k},
        "model_name": model_name, "history": history,
        "quality_status": quality_status, "quality_level": quality_level,
        "positive_sales_days": positive_days, "history_days": active_days,
        "demand_occurrence_rate": occurrence,
    }


def compare_forecasting_models(sales: pd.DataFrame, test_days: int = 14) -> pd.DataFrame:
    """Compare eligible candidate methods for one product's provided sales history."""
    history = _clean_series(sales)
    if history.attrs.get("invalid_observation_count", 0) > 0:
        return pd.DataFrame(columns=["model", "mae", "rmse", "mape", "wape"])
    if history.empty or len(history) < 35:
        return pd.DataFrame(columns=["model", "mae", "rmse", "mape", "wape"])
    names = [
        "7-Day Moving Average", "Seasonal Naive (7-day)",
        "Historical Mean", "Same Weekday Mean",
        "Gradient Boosting", "Random Forest",
    ]
    rows = []
    for name in names:
        result = _walk_forward_evaluate(history, name, test_days)
        if result:
            rows.append({"model": name, **result["metrics"]})
    return pd.DataFrame(rows).sort_values(["wape", "mae"], na_position="last").reset_index(drop=True)
