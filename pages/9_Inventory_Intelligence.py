import pandas as pd
import streamlit as st
from components.sidebar import render_sidebar
from services.tenant_scope import tenant_session
from services.inventory_replenishment_safeguards import (
    get_inventory_intelligence_with_incoming,
)

from ui.theme import apply_theme
from services.auth_service import require_auth
st.set_page_config(
    page_title="Inventory Intelligence | Inventra",
    page_icon="🧠",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()

st.title("🧠 Inventory Intelligence")
st.caption(
    "Forecast-aware stock analysis with sales-history quality safeguards "
    "and incoming purchase-order stock adjustments. Recommendations are advisory."
)


# Analysis settings
with st.sidebar:
    st.subheader("Analysis settings")

    horizon_days = st.selectbox(
        "Forecast horizon", [7, 14, 30, 60], index=2
    )
    lookback_days = st.selectbox(
        "Sales history window", [30, 90, 180, 365, 730], index=2
    )
    lead_time_days = st.number_input(
        "Supplier lead time (days)",
        min_value=0,
        max_value=365,
        value=7,
    )
    safety_stock_days = st.number_input(
        "Fallback safety stock (days)",
        min_value=0,
        max_value=365,
        value=3,
        help="Used only when reliable daily demand variability is unavailable.",
    )
    service_level = st.slider(
        "Target service level",
        min_value=0.90,
        max_value=0.99,
        value=0.95,
        step=0.01,
        help="Used to calculate statistical safety stock when history is reliable.",
    )
    dead_stock_days = st.selectbox(
        "Dead-stock observation period (days)", [90, 120, 180], index=0
    )

    run = st.button(
        "Analyze inventory",
        type="primary",
        width="stretch",
    )


# Session state
if "inventory_intelligence_result" not in st.session_state:
    st.session_state["inventory_intelligence_result"] = None


# Run inventory analysis
if run or st.session_state["inventory_intelligence_result"] is None:
    try:
        with st.spinner(
            "Analyzing stock, sales history, forecasts and incoming orders..."
        ):
            with tenant_session() as session:
                result = get_inventory_intelligence_with_incoming(
                    session,
                    horizon_days=int(horizon_days),
                    lookback_days=int(lookback_days),
                    lead_time_days=int(lead_time_days),
                    safety_stock_days=int(safety_stock_days),
                    service_level=float(service_level),
                    dead_stock_days=int(dead_stock_days),
                )


        st.session_state["inventory_intelligence_result"] = result

    except Exception as exc:
        st.error(
            f"Inventory analysis failed: {type(exc).__name__}: {exc}"
        )
        st.stop()

result = st.session_state["inventory_intelligence_result"]
rows = result.get("recommendations", [])

# Purchase-order data validation
po_issues = result.get("purchase_order_validation_issues", [])
po_issue_count = result.get("purchase_order_validation_issue_count", 0)

if po_issue_count > 0:
    st.error(
        f"Purchase-order data validation detected {po_issue_count} issue(s). "
        "Review the affected orders before relying on replenishment recommendations."
    )

    with st.expander("View purchase-order validation issues", expanded=True):
        for issue in po_issues:
            order_number = issue.get("order_number", "Unknown order")
            issue_type = issue.get("issue", "UNKNOWN_ISSUE")
            message = issue.get("message", "No additional details available.")
            product_id = issue.get("product_id")

            st.warning(
                f"**{order_number}** — {issue_type}\n\n{message}"
            )

            if product_id is not None:
                st.caption(f"Associated product ID: {product_id}")

else:
    st.success("Purchase-order data validation passed.")

# Analysis errors
if result.get("errors"):
    with st.expander("Some product analyses could not be completed"):
        for error in result["errors"]:
            st.warning(error)


# Summary metrics
c1, c2, c3, c4 = st.columns(4)
c1.metric("Products analyzed", result.get("total_products", 0))
c2.metric("Critical stock", result.get("critical_count", 0))
c3.metric("High risk", result.get("high_count", 0))
c4.metric("Manual review required", result.get("review_required_count", 0))

c5, c6, c7 = st.columns(3)
c5.metric("Purchase-order issues", result.get("purchase_order_validation_issue_count", 0))
c6.metric("Overstocked", result.get("overstock_count", 0))
c7.metric("Dead-stock candidates", result.get("dead_stock_candidate_count", 0))
st.caption(
    f"Slow-moving products: {result.get('slow_moving_count', 0)} · "
    f"Target service level: {service_level:.0%} · "
    f"Dead-stock review window: {dead_stock_days} days"
)
st.info(
    "Safety rules: low-quality or unavailable sales history is not treated as "
    "reliable evidence of low demand. Such products require manual review. "
    "Incoming quantities from eligible purchase orders are considered before "
    "suggesting additional replenishment. Zero stock remains visible as a "
    "critical operational condition."
)


# Recommendations table
if not rows:
    st.success("No active products were returned for analysis.")
    st.stop()

df = pd.DataFrame(rows)

preferred = [
    "product_name",
    "sku",
    "current_stock",
    "sales_velocity_units_per_day",
    "sales_velocity_status",
    "estimated_days_until_stockout",
    "predicted_stockout_date",
    "incoming_purchase_order_quantity",
    "inventory_position_including_incoming",
    "risk_level",
    "history_quality",
    "forecast_status",
    "forecast_daily_demand",
    "safety_stock_quantity",
    "safety_stock_method",
    "reorder_point",
    "days_of_cover",
    "inventory_classification",
    "suggested_order_quantity",
    "adjusted_suggested_order_quantity",
    "replenishment_action",
    "replenishment_explanation",
    "recommendation",
    "review_required",
]

visible = [column for column in preferred if column in df.columns]

st.subheader("Replenishment recommendations")

st.caption(
    "Incoming stock represents the remaining quantity on eligible purchase "
    "orders. Adjusted order quantity accounts for incoming stock; products "
    "requiring manual review should not be ordered automatically."
)

st.dataframe(
    df[visible],
    width="stretch",
    hide_index=True,
)


# Inventory classifications
st.subheader("Inventory classifications")
classification_columns = [
    column for column in [
        "product_name", "sku", "inventory_classification", "current_stock",
        "days_of_cover", "last_sale_date", "classification_note",
    ] if column in df.columns
]
st.dataframe(
    df.loc[
        df.get("inventory_classification", pd.Series(index=df.index, dtype=str)).isin(
            ["OVERSTOCKED", "SLOW_MOVING", "DEAD_STOCK_CANDIDATE", "REVIEW"]
        ),
        classification_columns,
    ],
    width="stretch",
    hide_index=True,
)


# Seasonality insights
with st.expander("Seasonality insights", expanded=False):
    seasonal_rows = [row for row in rows if row.get("seasonality")]
    if not seasonal_rows:
        st.info("No seasonality results are available for the selected history window.")
    for row in seasonal_rows:
        seasonal = row.get("seasonality", {})
        st.markdown(f"**{row.get('product_name', 'Product')} ({row.get('sku', '—')})**")
        st.write(f"Weekly pattern: {seasonal.get('weekly_status', 'Unavailable')}")
        weekly = seasonal.get("weekly_pattern", {})
        if weekly:
            st.write(f"Highest average weekday: {weekly.get('highest_average_weekday', '—')}")
            st.dataframe(
                pd.DataFrame(
                    list(weekly.get("average_units_by_weekday", {}).items()),
                    columns=["Weekday", "Average recorded units"],
                ),
                width="stretch",
                hide_index=True,
            )
        st.write(f"Recurring monthly pattern: {seasonal.get('monthly_status', 'Unavailable')}")
        monthly = seasonal.get("monthly_pattern", {}).get("average_units_by_month", {})
        if monthly:
            st.dataframe(
                pd.DataFrame(list(monthly.items()), columns=["Month", "Average recorded units"]),
                width="stretch",
                hide_index=True,
            )
        for warning in seasonal.get("seasonality_warnings", []):
            st.caption(warning)


# Manual review section
review_rows = [
    row for row in rows
    if row.get("review_required")
]

if review_rows:
    st.subheader("Products requiring manual review")

    for row in review_rows:
        product_name = row.get("product_name", "Product")
        risk_level = row.get("risk_level", "REVIEW")

        with st.expander(f"{product_name} — {risk_level}"):
            st.write(
                row.get(
                    "recommendation",
                    "Review this product before making a replenishment decision.",
                )
            )

            st.write(
                f"History quality: **{row.get('history_quality', 'Unknown')}**"
            )

            if row.get("forecast_daily_demand") is not None:
                st.write(
                    "Unvalidated forecast: "
                    f"**{row['forecast_daily_demand']:.3f} units/day**"
                )

            if row.get("incoming_purchase_order_quantity") is not None:
                st.write(
                    "Incoming purchase-order quantity: "
                    f"**{row['incoming_purchase_order_quantity']} units**"
                )

            if row.get("adjusted_suggested_order_quantity") is not None:
                st.write(
                    "Adjusted suggested order quantity: "
                    f"**{row['adjusted_suggested_order_quantity']} units**"
                )

            if row.get("replenishment_explanation"):
                st.write(
                    f"Replenishment explanation: "
                    f"{row['replenishment_explanation']}"
                )

            for reason in row.get("reasons", []):
                st.write(f"- {reason}")

            for warning in row.get("warnings", []):
                st.warning(warning)


# CSV export
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    "Download inventory intelligence CSV",
    data=csv,
    file_name="inventra_inventory_intelligence.csv",
    mime="text/csv",
)

# Footer
st.caption(
    "This analysis is read-only. It does not create purchase orders or change "
    "stock. Forecast reliability and stock risk are separate signals. "
    "Review recommendations before placing orders."
)
