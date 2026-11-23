import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from services.forecasting_service import get_products_for_forecasting
from services.forecast_quality_integration import forecast_product_with_quality
from services.auth_service import require_auth
from ui.theme import apply_theme

# Configure the page first
st.set_page_config(
    page_title="Demand Forecasting | Inventra",
    page_icon="📈",
    layout="wide",
)

# Initialize the shared application layout
require_auth()
apply_theme()
render_sidebar()

# Page content starts here
st.title("📈 Demand Forecasting")
st.caption("Forecasts include a separate assessment of sales-history quality.")

with tenant_session() as session:
    products = get_products_for_forecasting(session)

if not products:
    st.warning("No active products found. Add a product before forecasting.")
    st.stop()

options = {f"{p.name} ({p.sku})": p.id for p in products}
left, right = st.columns([3, 1])
with left:
    selected = st.selectbox("Select Product", list(options.keys()))
with right:
    horizon = st.selectbox("Forecast Horizon", [7, 14, 30, 60, 90], index=2, format_func=lambda x: f"{x} days")

product_id = options[selected]
if st.button("Run Forecast", type="primary"):
    st.session_state["inventra_quality_forecast_key"] = (product_id, int(horizon))

key = st.session_state.get("inventra_quality_forecast_key")
if not key or key != (product_id, int(horizon)):
    st.info("Choose a product and horizon, then select **Run Forecast**.")
    st.stop()

with st.spinner("Evaluating sales history and forecasting demand..."):
    with tenant_session() as session:
        result = forecast_product_with_quality(
            session=session, product_id=product_id, horizon_days=int(horizon)
        )

st.subheader("Forecast and Data Quality")
st.info(result.get("message", "Forecast evaluation complete."))
quality = result.get("history_quality", {})
qlevel = result.get("history_quality_level", "INSUFFICIENT")
op_status = result.get("operational_quality_status", "Not assessed")
op_level = result.get("operational_quality_level", "yellow")

if op_level == "green":
    st.success(f"Operational forecast status: {op_status}")
elif op_level == "red":
    st.error(f"Operational forecast status: {op_status}")
else:
    st.warning(f"Operational forecast status: {op_status}")

q1, q2, q3, q4 = st.columns(4)
q1.metric("History Quality", qlevel)
q2.metric("Calendar Days", quality.get("calendar_days", "—"))
q3.metric("Positive-Sales Days", quality.get("positive_sales_days", "—"))
q4.metric("Sales-Day Rate", f"{quality.get('positive_sales_day_rate', 0):.1%}" if quality else "—")

st.write(f"**History window:** {quality.get('start_date', '—')} to {quality.get('end_date', '—')}")
st.write(f"**Total units sold:** {quality.get('total_units_sold', '—')}")
st.write(f"**Average units per calendar day:** {quality.get('average_units_per_calendar_day', '—')}")
st.write(f"**Recommendation:** {result.get('history_quality_recommendation', 'Review history quality.')}")
for warning in result.get("history_quality_warnings", []):
    st.warning(warning)

forecast = result.get("forecast")
if forecast is None or forecast.empty:
    st.warning("No usable forecast is available. Review sales history before making replenishment decisions.")
    st.stop()

st.subheader("Forecast Summary")
a, b, c = st.columns(3)
a.metric("Forecast Horizon", f"{horizon} days")
b.metric("Expected Demand", f"{forecast['predicted_demand'].sum():,.2f} units")
c.metric("Average Daily Demand", f"{forecast['predicted_demand'].mean():,.3f} units")
st.write(f"**Forecast method:** {result.get('model_name') or 'Not available'}")

metrics = result.get("metrics")
if metrics:
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("MAE", "N/A" if metrics.get("mae") is None else f"{metrics['mae']:.3f}")
    m2.metric("RMSE", "N/A" if metrics.get("rmse") is None else f"{metrics['rmse']:.3f}")
    m3.metric("WAPE", "N/A" if metrics.get("wape") is None else f"{metrics['wape']:.2f}%")
    m4.metric("MAPE", "N/A" if metrics.get("mape") is None else f"{metrics['mape']:.2f}%")
else:
    st.warning("No reliable validation metrics are available for this history pattern.")

history = result.get("history")
if history is not None and not history.empty:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["date"], y=history["quantity"], mode="lines", name="Recorded sales"))
    fig.add_trace(go.Scatter(x=forecast["date"], y=forecast["predicted_demand"], mode="lines+markers", name="Forecast"))
    fig.update_layout(xaxis_title="Date", yaxis_title="Units", hovermode="x unified", template="plotly_white")
    st.plotly_chart(fig, width="stretch")

shown = forecast.copy()
shown["date"] = pd.to_datetime(shown["date"]).dt.date
st.dataframe(shown.rename(columns={"date": "Forecast Date", "predicted_demand": "Predicted Demand"}), width="stretch", hide_index=True)
st.download_button(
    "Download Forecast CSV",

    data=shown.to_csv(index=False).encode("utf-8"),

    file_name="inventra_forecast_with_quality.csv",
    mime="text/csv",
)
st.caption("Forecast quality is not a guarantee of future sales. Review stock availability and transaction completeness.")
