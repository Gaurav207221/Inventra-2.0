from datetime import datetime, timedelta
from pathlib import Path
import logging
import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
# Register all SQLAlchemy models before using any ORM model.
import models
models.register_models()
from models.product import Product
from models.inventory import Inventory
from models.sales import Sale, SaleItem
from models.purchase_order import PurchaseOrder
from ui.theme import apply_theme, page_header
from services.auth_service import require_auth
from components.sidebar import render_sidebar

PROJECT_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)



def _money(value) -> float:
    """Convert Decimal/None values into safe numeric values for charts and metrics."""
    return float(value or 0)


def _load_dashboard_data():
    """Load dashboard figures from the current Inventra 2.0 database."""
    cutoff = datetime.now() - timedelta(days=30)
    active_po_statuses = {"DRAFT", "APPROVED", "ORDERED", "PARTIAL"}

    with tenant_session() as session:
        inventory_rows = session.execute(
            select(Product, Inventory.quantity)
            .outerjoin(Inventory, Inventory.product_id == Product.id)
            .where(Product.is_active.is_(True))
            .order_by(Product.name)
        ).all()

        completed_sales = session.scalars(
            select(Sale).where(
                Sale.status == "COMPLETED",
                Sale.created_at >= cutoff,
            ).order_by(Sale.created_at)
        ).all()

        top_product_rows = session.execute(
            select(Product.name, func.sum(SaleItem.line_total).label("revenue"))
            .join(SaleItem, SaleItem.product_id == Product.id)
            .join(Sale, Sale.id == SaleItem.sale_id)
            .where(
                Sale.status == "COMPLETED",
                Sale.created_at >= cutoff,
                Product.is_active.is_(True),
            )
            .group_by(Product.id, Product.name)
            .order_by(func.sum(SaleItem.line_total).desc())
            .limit(8)
        ).all()

        purchase_orders = session.scalars(select(PurchaseOrder)).all()

        products = []
        for product, quantity in inventory_rows:
            stock = _money(quantity)
            minimum = int(product.min_stock or 0)
            maximum = int(product.max_stock or 0)
            products.append(
                {
                    "id": product.id,
                    "name": product.name,
                    "sku": product.sku,
                    "category": product.category or "Uncategorized",
                    "unit": product.unit or "unit",
                    "stock": stock,
                    "minimum": minimum,
                    "maximum": maximum,
                    "cost_price": _money(product.cost_price),
                    "selling_price": _money(product.selling_price),
                    "supplier": (
                        product.preferred_supplier.name
                        if product.preferred_supplier is not None
                        else "Not assigned"
                    ),
                }
            )

        sales_by_day = {}
        for sale in completed_sales:
            if sale.created_at:
                day = sale.created_at.date().isoformat()
                sales_by_day[day] = sales_by_day.get(day, 0.0) + _money(sale.total_amount)

        return {
            "products": products,
            "completed_sales": completed_sales,
            "sales_by_day": sales_by_day,
            "top_products": [(name, _money(revenue)) for name, revenue in top_product_rows],
            "active_pos": sum(1 for po in purchase_orders if po.status in active_po_statuses),
        }


def _render_sidebar():
    render_sidebar()


def _render_dashboard(data):
    products = data["products"]
    sales = data["completed_sales"]
    sales_by_day = data["sales_by_day"]
    top_products = data["top_products"]

    total_products = len(products)
    total_units = sum(p["stock"] for p in products)
    inventory_value = sum(p["stock"] * p["cost_price"] for p in products)
    revenue_30d = sum(_money(sale.total_amount) for sale in sales)
    out_of_stock_products = [p for p in products if p["stock"] <= 0]
    low_stock_products = [p for p in products if 0 < p["stock"] <= p["minimum"]]
    attention_products = [p for p in products if p["stock"] <= p["minimum"]]
    excess_products = [p for p in products if p["maximum"] > 0 and p["stock"] > p["maximum"]]
    alert_count = len(out_of_stock_products) + len(low_stock_products) + len(excess_products)

    page_header(
        "CONTROL CENTER",
        "Inventra Dashboard",
        "Real-time inventory intelligence and business overview.",
    )
    st.markdown("### Good to see you.")
    st.caption(
        "A live overview of stock, sales, purchasing, and inventory risk. "
        "Recommendations are advisory and use the records currently stored in Inventra."
    )

    # Primary KPI row inspired by the Inventra 1.0 dashboard.
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("💰 Revenue · 30 days", f"₹{revenue_30d:,.0f}")
    c2.metric("📦 Units in stock", f"{total_units:,.0f}")
    c3.metric("💰 Inventory value", f"₹{inventory_value:,.0f}", help="On-hand stock multiplied by cost price")
    c4.metric("🚨 Inventory alerts", f"{alert_count:,}", help="Products at/below minimum stock plus products above maximum stock")

    # Secondary KPI row.
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("📦 Active products", f"{total_products:,}")
    c2.metric("🔴 Out of stock", f"{len(out_of_stock_products):,}")
    c3.metric("🟠 Low stock", f"{len(low_stock_products):,}")
    c4.metric("🛒 Active purchase orders", f"{data['active_pos']:,}")

    st.divider()
    st.subheader("⚡ Quick Actions")
    q1, q2, q3, q4 = st.columns(4)
    with q1:
        st.page_link("pages/2_Inventory.py", label="Open Inventory", icon="📦")
    with q2:
        st.page_link("pages/5_Purchase_Orders.py", label="Purchase Orders", icon="🧾")
    with q3:
        st.page_link("pages/6_Forecasting.py", label="Demand Forecast", icon="📈")
    with q4:
        st.page_link("pages/7_AI_Copilot.py", label="Ask AI Copilot", icon="🤖")

    st.divider()
    st.subheader("📈 Sales Analytics")
    left, right = st.columns(2)
    with left:
        if sales_by_day:
            daily_df = pd.DataFrame(
                [{"Date": day, "Revenue": revenue} for day, revenue in sorted(sales_by_day.items())]
            )
            fig = px.area(
                daily_df,
                x="Date",
                y="Revenue",
                title="Revenue Trend · Last 30 Days",
                markers=True,
            )
            fig.update_layout(margin=dict(l=10, r=10, t=55, b=10), hovermode="x unified")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No completed sales recorded in the last 30 days.")

    with right:
        if top_products:
            top_df = pd.DataFrame(
                [{"Product": name, "Revenue": revenue} for name, revenue in top_products]
            ).sort_values("Revenue", ascending=True)
            fig = px.bar(
                top_df,
                x="Revenue",
                y="Product",
                orientation="h",
                title="Top Products by Revenue · Last 30 Days",
                text_auto=".2s",
            )
            fig.update_layout(margin=dict(l=10, r=10, t=55, b=10))
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("Product revenue will appear here when completed sales contain line items.")

    # Stock mix chart adds a useful visual overview to the 1.0 layout.
    st.divider()
    st.subheader("📊 Stock by Category")
    category_totals = {}
    for product in products:
        category_totals[product["category"]] = category_totals.get(product["category"], 0) + product["stock"]
    category_totals = {k: v for k, v in category_totals.items() if v > 0}
    if category_totals:
        category_df = pd.DataFrame(
            [{"Category": name, "Units": units} for name, units in category_totals.items()]
        ).sort_values("Units", ascending=False)
        fig = px.bar(category_df, x="Category", y="Units", title="Units on Hand by Category")
        fig.update_layout(margin=dict(l=10, r=10, t=55, b=10))
        st.plotly_chart(fig, width="stretch")
    else:
        st.info("No stock quantities are available for the category chart.")

    # Attention panel.
    st.divider()
    st.subheader("🚨 Needs Attention")
    if not attention_products and not excess_products:
        st.success("All active products are within their configured stock range.")
    else:
        for product in out_of_stock_products[:5]:
            st.error(
                f"🔴 **{product['name']}** (`{product['sku']}`) — out of stock; "
                f"minimum level: {product['minimum']} {product['unit']}."
            )
        for product in low_stock_products[:5]:
            st.warning(
                f"🟠 **{product['name']}** (`{product['sku']}`) — "
                f"{product['stock']:g} {product['unit']} on hand; "
                f"minimum level: {product['minimum']}."
            )
        for product in excess_products[:3]:
            st.info(
                f"🔵 **{product['name']}** (`{product['sku']}`) — "
                f"{product['stock']:g} {product['unit']} on hand, above maximum {product['maximum']}."
            )

    # Low-stock product table.
    st.divider()
    st.subheader("📦 Low Stock Products")
    if attention_products:
        low_df = pd.DataFrame(
            [
                {
                    "Product": p["name"],
                    "SKU": p["sku"],
                    "Category": p["category"],
                    "Current Stock": p["stock"],
                    "Minimum": p["minimum"],
                    "Maximum": p["maximum"],
                    "Unit": p["unit"],
                    "Supplier": p["supplier"],
                }
                for p in attention_products
            ]
        )
        st.dataframe(low_df, width="stretch", hide_index=True)
    else:
        st.success("All products are above their minimum stock level.")

    st.caption(
        f"Dashboard values are calculated from the active database. "
        f"All-time completed sales revenue is not estimated; the revenue KPI above covers the last 30 days. "
        f"Products currently above maximum stock: {len(excess_products)}."
    )

def main():
    st.set_page_config(
        page_title="Inventra | Inventory Intelligence",
        page_icon="📦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    apply_theme()

    require_auth()
    _render_sidebar()

    try:
        data = _load_dashboard_data()
    except SQLAlchemyError:
        logger.exception("Failed to load Inventra dashboard data.")

        st.error(
            "The dashboard could not load data from the Inventra database."
        )
        st.info(
            "Please try again shortly. If the problem persists, "
            "contact the application administrator."
        )
        st.stop()

    _render_dashboard(data)


if __name__ == "__main__":
    main()