import pandas as pd
import streamlit as st
from sqlalchemy import select, desc, func
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.product import Product
from models.inventory import Inventory
from models.sales import Sale, SaleItem
from models.purchase_order import PurchaseOrder
from components.sidebar import render_sidebar
from ui.theme import apply_theme, page_header
from services.auth_service import require_auth
st.set_page_config(page_title="Reports | Inventra", page_icon="📑", layout="wide")
apply_theme()
require_auth()
render_sidebar()
page_header("ANALYTICS WORKSPACE", "Reports & analytics", "Export operational snapshots for inventory, sales, and purchasing.")
with tenant_session() as session:
    stock_rows = session.execute(select(Product.name, Product.sku, Product.category, Product.cost_price, Product.selling_price, Product.min_stock, Inventory.quantity).join(Inventory, Inventory.product_id == Product.id, isouter=True).where(Product.is_active.is_(True)).order_by(Product.name)).all()
    sales = session.scalars(select(Sale).where(Sale.status == "COMPLETED").order_by(desc(Sale.created_at))).all()

    orders = session.scalars(select(PurchaseOrder).order_by(desc(PurchaseOrder.created_at))).all()

    # YEARLY SALES ANALYTICS
    yearly_sales = session.execute(
        select(
            func.strftime("%Y", Sale.created_at).label("year"),
            func.count(Sale.id).label("total_invoices"),
            func.sum(Sale.total_amount).label("revenue"),
        )
        .where(Sale.status == "COMPLETED")
        .group_by(func.strftime("%Y", Sale.created_at))
        .order_by(func.strftime("%Y", Sale.created_at))
    ).all()


    # MONTHLY SALES ANALYTICS
    monthly_sales = session.execute(
        select(
            func.strftime("%Y-%m", Sale.created_at).label("month"),
            func.count(Sale.id).label("total_invoices"),
            func.sum(Sale.total_amount).label("revenue"),
        )
        .where(Sale.status == "COMPLETED")
        .group_by(func.strftime("%Y-%m", Sale.created_at))
        .order_by(func.strftime("%Y-%m", Sale.created_at))
    ).all()

    # CATEGORY-WISE SALES ANALYTICS
    category_sales = session.execute(
        select(
            func.coalesce(
                Product.category, "Uncategorized"
            ).label("category"),
            func.count(
                func.distinct(Sale.id)
            ).label("total_invoices"),
            func.count(
                func.distinct(Product.id)
            ).label("total_products"),
            func.sum(
                SaleItem.quantity
            ).label("units_sold"),
            func.sum(
                SaleItem.line_total
            ).label("revenue"),
        )
        .join(SaleItem, SaleItem.sale_id == Sale.id)
        .join(Product, Product.id == SaleItem.product_id)
        .where(Sale.status == "COMPLETED")
        .group_by(
            func.coalesce(Product.category, "Uncategorized")
        )
        .order_by(func.sum(SaleItem.line_total).desc())
    ).all()

    # PRODUCT-WISE SALES ANALYTICS
    product_sales = session.execute(
        select(
            Product.id.label("product_id"),
            Product.name.label("product"),
            Product.sku.label("sku"),
            func.coalesce(
                Product.category, "Uncategorized"
            ).label("category"),
            func.count(
                func.distinct(Sale.id)
            ).label("total_invoices"),
            func.coalesce(
                func.sum(SaleItem.quantity), 0
            ).label("units_sold"),
            func.coalesce(
                func.sum(SaleItem.line_total), 0
            ).label("revenue"),
        )
        .outerjoin(
            SaleItem,
            SaleItem.product_id == Product.id,
        )
        .outerjoin(
            Sale,
            (Sale.id == SaleItem.sale_id)
            & (Sale.status == "COMPLETED"),
        )
        .where(Product.is_active.is_(True))
        .group_by(
            Product.id,
            Product.name,
            Product.sku,
            Product.category,
        )
        .order_by(
            func.sum(SaleItem.line_total).desc().nullslast()
        )
    ).all()
stock = pd.DataFrame([{"Product":r.name,"SKU":r.sku,"Category":r.category or "Uncategorized","Quantity":float(r.quantity or 0),"Minimum stock":int(r.min_stock or 0),"Cost price":float(r.cost_price or 0),"Selling price":float(r.selling_price or 0),"Stock value":float(r.quantity or 0)*float(r.cost_price or 0),"Status":"Out of stock" if float(r.quantity or 0)<=0 else "Low stock" if float(r.quantity or 0)<=float(r.min_stock or 0) else "Healthy"} for r in stock_rows])
sales_df = pd.DataFrame([{"Sale ID":s.id,"Date":str(s.created_at or ""),"Status":s.status,"Total":float(s.total_amount or 0)} for s in sales])
orders_df = pd.DataFrame([{"Order ID":o.id,"Supplier ID":o.supplier_id,"Created":str(o.created_at or ""),"Status":o.status,"Total":float(o.total_amount or 0)} for o in orders])
a,b,c=st.columns(3)
a.metric("Active products",len(stock))
a_value=float(stock["Stock value"].sum()) if not stock.empty else 0
b.metric("Inventory cost value",f"₹{a_value:,.2f}")
c.metric("Completed sales",len(sales_df))
t1, t2, t3, t4 = st.tabs([
    "Inventory snapshot",
    "Sales history",
    "Purchase orders",
    "Sales Trends",
])
with t1:
    st.dataframe(stock,width="stretch",hide_index=True)
    if not stock.empty: st.download_button("Export inventory CSV",stock.to_csv(index=False).encode("utf-8-sig"),file_name="inventra_inventory_report.csv",mime="text/csv")
    else: st.info("No active product records are available yet.")
with t2:
    st.dataframe(sales_df,width="stretch",hide_index=True)
    if not sales_df.empty: st.download_button("Export sales CSV",sales_df.to_csv(index=False).encode("utf-8-sig"),file_name="inventra_sales_report.csv",mime="text/csv")
    else: st.info("No completed sales are recorded yet.")
with t3:
    st.dataframe(orders_df,width="stretch",hide_index=True)
    if not orders_df.empty: st.download_button("Export purchase orders CSV",orders_df.to_csv(index=False).encode("utf-8-sig"),file_name="inventra_purchase_orders_report.csv",mime="text/csv")
    else: st.info("No purchase orders are recorded yet.")

# SALES TRENDS
with t4:
    st.subheader("Sales Performance Analytics")

    yearly_df = pd.DataFrame(
        [
            {
                "Year": row.year,
                "Invoices": row.total_invoices,
                "Revenue": float(row.revenue or 0),
            }
            for row in yearly_sales
        ]
    )

    monthly_df = pd.DataFrame(
        [
            {
                "Month": pd.to_datetime(row.month).strftime("%b %Y"),
                "Month Key": row.month,
                "Invoices": row.total_invoices,
                "Revenue": float(row.revenue or 0),
            }
            for row in monthly_sales
        ]
    )

    if yearly_df.empty:
        st.info("No historical sales data is available.")
    else:
        total_revenue = yearly_df["Revenue"].sum()
        total_invoices = yearly_df["Invoices"].sum()
        average_order_value = (
            total_revenue / total_invoices
            if total_invoices else 0
        )

        k1, k2, k3 = st.columns(3)

        k1.metric("Total Revenue", f"₹{total_revenue:,.2f}")
        k2.metric("Completed Invoices", f"{total_invoices:,}")
        k3.metric("Average Order Value", f"₹{average_order_value:,.2f}")

        st.divider()

        st.markdown("### Yearly Sales Performance")

        st.bar_chart(
            yearly_df.set_index("Year")["Revenue"],
            y_label="Revenue (₹)",
        )

        st.dataframe(
            yearly_df,
            width="stretch",
            hide_index=True,
        )

        st.divider()

        st.markdown("### Monthly Sales Performance")

        if not monthly_df.empty:
            monthly_display = monthly_df.tail(12).copy()

            st.line_chart(
                monthly_display.set_index("Month")["Revenue"],
                y_label="Revenue (₹)",
            )

            st.dataframe(
                monthly_display.drop(columns=["Month Key"]),
                width="stretch",
                hide_index=True,
            )
            st.divider()
            st.markdown("### Category-wise Sales Performance")

            category_df = pd.DataFrame(
                [
                    {
                        "Category": row.category,
                        "Invoices": row.total_invoices,
                        "Products": row.total_products,
                        "Units Sold": float(row.units_sold or 0),
                        "Revenue": float(row.revenue or 0),
                    }
                    for row in category_sales
                ]
            )
        st.divider()
        st.markdown("### Product-wise Sales Performance")

        product_df = pd.DataFrame(
            [
                {
                    "Product": row.product,
                    "SKU": row.sku,
                    "Category": row.category,
                    "Invoices": row.total_invoices,
                    "Units Sold": float(row.units_sold or 0),
                    "Revenue": float(row.revenue or 0),
                }
                for row in product_sales
            ]
        )

        if not product_df.empty:
            product_df["Revenue Share (%)"] = (
                product_df["Revenue"]
                / product_df["Revenue"].sum()
                * 100
            ).round(2)

            st.markdown("#### Top 10 Products by Revenue")

            top_revenue = product_df.head(10)

            st.bar_chart(
                top_revenue.set_index("Product")["Revenue"],
                y_label="Revenue (₹)",
            )

            st.markdown("#### Top 10 Products by Units Sold")

            top_quantity = product_df.sort_values(
                "Units Sold", ascending=False
            ).head(10)

            st.bar_chart(
                top_quantity.set_index("Product")["Units Sold"],
                y_label="Units Sold",
            )

            st.markdown("#### Complete Product Sales Report")

            st.metric("Products in Report", len(product_df))

            st.metric(
                "Products Without Sales",
                int((product_df["Units Sold"] == 0).sum())
            )

            st.dataframe(
                product_df,
                width="stretch",
                hide_index=True,
                height="content",
            )

            st.download_button(
                "Export Product Sales Report",
                product_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="inventra_product_sales_report.csv",
                mime="text/csv",
            )

        else:
            st.info("No product-wise sales data is available.")

            if not category_df.empty:
                category_df["Revenue Share (%)"] = (
                    category_df["Revenue"]
                    / category_df["Revenue"].sum()
                    * 100
                ).round(2)

                st.bar_chart(
                    category_df.set_index("Category")["Revenue"],
                    y_label="Revenue (₹)",
                )

                st.dataframe(
                    category_df,
                    width="stretch",
                    hide_index=True,
                )

                st.download_button(
                    "Export Category Report",
                    category_df.to_csv(index=False).encode("utf-8-sig"),
                    file_name="inventra_category_sales_report.csv",
                    mime="text/csv",
                )
            else:
                st.info("No category-wise sales data is available.")
st.caption("Reports are read-only snapshots of the current database. Exported files contain operational records; store them appropriately.")
