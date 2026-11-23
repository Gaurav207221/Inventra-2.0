import pandas as pd
import streamlit as st

from components.sidebar import render_sidebar
from database.connection import get_db_session
from services.auth_service import require_auth
from services.inventory_replenishment_safeguards import (
    get_inventory_intelligence_with_incoming,
)
from services.recommendation_engine_service import build_business_recommendations
from ui.theme import apply_theme

st.set_page_config(
    page_title="Business Recommendations | Inventra",
    page_icon="💡",
    layout="wide",
)
apply_theme()
require_auth()
render_sidebar()

st.title("💡 Intelligent Recommendation Engine")
st.caption(
    "Explainable, deterministic business recommendations built on Phase 6 "
    "inventory intelligence and completed sales history. Advisory only."
)

with st.sidebar:
    st.subheader("Recommendation settings")
    period_days = st.selectbox("Sales comparison period", [14, 30, 60, 90], index=1)
    decline_threshold = st.slider(
        "Declining-sales threshold (%)", min_value=10, max_value=60,
        value=20, step=5,
    )
    horizon_days = st.selectbox("Forecast horizon", [7, 14, 30, 60], index=2)
    lookback_days = st.selectbox("Sales history window", [30, 90, 180, 365], index=2)
    lead_time_days = st.number_input("Supplier lead time (days)", 0, 365, 7)
    safety_stock_days = st.number_input("Fallback safety stock (days)", 0, 365, 3)
    service_level = st.slider("Target service level", 0.90, 0.99, 0.95, 0.01)
    dead_stock_days = st.selectbox("Dead-stock observation period", [90, 120, 180], index=0)
    run = st.button("Generate recommendations", type="primary", width="stretch")

if "phase7_recommendation_result" not in st.session_state:
    st.session_state["phase7_recommendation_result"] = None

if run or st.session_state["phase7_recommendation_result"] is None:
    try:
        with st.spinner("Analyzing inventory, forecasts, sales trends and suppliers..."):
            db_generator = get_db_session()
            session = next(db_generator)
            try:
                phase6_result = get_inventory_intelligence_with_incoming(
                    session,
                    horizon_days=int(horizon_days),
                    lookback_days=int(lookback_days),
                    lead_time_days=int(lead_time_days),
                    safety_stock_days=int(safety_stock_days),
                    service_level=float(service_level),
                    dead_stock_days=int(dead_stock_days),
                )
                result = build_business_recommendations(
                    session,
                    phase6_result,
                    period_days=int(period_days),
                    decline_threshold_pct=float(decline_threshold),
                )
            finally:
                db_generator.close()
        st.session_state["phase7_recommendation_result"] = result
    except Exception as exc:
        st.error(f"Recommendation generation failed: {type(exc).__name__}: {exc}")
        st.stop()

result = st.session_state["phase7_recommendation_result"]
summary = result.get("summary", {})
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Restock", summary.get("restock", 0))
c2.metric("Critical", summary.get("critical", 0))
c3.metric("Declining sales", summary.get("declining", 0))
c4.metric("High performers", summary.get("high_performing", 0))
c5.metric("No supplier match", summary.get("supplier_unavailable", 0))

st.info(result.get("note", "Advisory recommendations only."))

rows = result.get("recommendations", [])
if not rows:
    st.success("No business recommendations were generated for the selected period.")
else:
    filter_type = st.multiselect(
        "Filter recommendation type",
        ["RESTOCK", "DECLINING_SALES", "HIGH_PERFORMER"],
        default=["RESTOCK", "DECLINING_SALES", "HIGH_PERFORMER"],
    )
    visible = [row for row in rows if row.get("type") in filter_type]
    table_rows = []
    for row in visible:
        supplier = row.get("supplier") or {}
        metrics = row.get("metrics") or {}
        table_rows.append({
            "Type": row.get("type"),
            "Priority": row.get("priority"),
            "Product": row.get("product_name"),
            "SKU": row.get("sku"),
            "Current Stock": row.get("current_stock"),
            "Recommended Qty": row.get("recommended_quantity"),
            "Review Required": row.get("review_required"),
            "Supplier": supplier.get("supplier_name", "Not identified"),
            "Action": row.get("action"),
        })
    st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

    st.subheader("Why these recommendations?")
    for index, row in enumerate(visible, start=1):
        title = (
            f"{index}. [{row.get('priority')}] {row.get('type')} — "
            f"{row.get('product_name')} ({row.get('sku')})"
        )
        with st.expander(title):
            st.write(f"**Suggested action:** {row.get('action')}")
            st.write(f"**Confidence:** {row.get('confidence')}")
            st.write(f"**Manual review:** {'Yes' if row.get('review_required') else 'No'}")
            for reason in row.get("reasons", []):
                st.markdown(f"- {reason}")
            supplier = row.get("supplier")
            if supplier:
                st.write(
                    f"**Supplier:** {supplier.get('supplier_name')} "
                    f"({supplier.get('basis')}, {supplier.get('confidence')} confidence)"
                )
                st.caption(supplier.get("explanation", ""))
            metrics = row.get("metrics") or {}
            if metrics:
                st.json(metrics)

with st.expander("Analysis metadata"):
    st.write(f"Generated: {result.get('generated_at')}")
    st.write(f"Active products analyzed: {result.get('total_products', 0)}")
    st.json(result.get("sales_comparison", {}))
    st.caption("Only completed sales are included. No database records are modified.")
