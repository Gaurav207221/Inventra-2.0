import streamlit as st
import pandas as pd

from decimal import Decimal
from sqlalchemy import select, desc
from sqlalchemy.exc import SQLAlchemyError
from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.product import Product
from models.inventory import Inventory
from models.sales import Sale, SaleItem
from services.sales_service import (
    create_sale,
    SalesError,
    SalesValidationError,
    SalesStockError,
    SalesProductNotFoundError,
)



# PAGE CONFIGURATION
from ui.theme import apply_theme
from services.auth_service import require_auth, require_role, audit_action
st.set_page_config(
    page_title="Sales | Inventra",
    page_icon="🛒",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()
st.title("🛒 Sales Management")
st.caption(
    "Create sales invoices, process transactions, and track sales history."
)



# LOAD ACTIVE PRODUCTS
try:
    with tenant_session() as session:
        products = session.scalars(
            select(Product)
            .where(Product.is_active.is_(True))
            .order_by(Product.name)
        ).all()

        product_options = {
            f"{product.name} | SKU: {product.sku}": product.id
            for product in products
        }

except SQLAlchemyError:
    st.error("Unable to load products from the database.")
    st.stop()


if not product_options:
    st.warning("No active products found. Add products before recording sales.")
    st.stop()



# SALES SUMMARY
try:
    with tenant_session() as session:
        sales = session.scalars(
            select(Sale)
            .where(Sale.status == "COMPLETED")
            .order_by(desc(Sale.created_at))
        ).all()

        total_sales = len(sales)

        total_revenue = sum(
            (sale.total_amount for sale in sales),
            Decimal("0.00"),
        )

        today = pd.Timestamp.now().date()

        todays_revenue = sum(
            (
                sale.total_amount
                for sale in sales
                if sale.created_at.date() == today
            ),
            Decimal("0.00"),
        )

    col1, col2, col3 = st.columns(3)

    col1.metric("Completed Sales", total_sales)
    col2.metric("Total Revenue", f"₹{total_revenue:,.2f}")
    col3.metric("Today's Revenue", f"₹{todays_revenue:,.2f}")

except SQLAlchemyError:
    st.error("Unable to load sales summary.")
    st.stop()


st.divider()


# CREATE A SALE
# CREATE A SALE
st.subheader("Create Sales Invoice")

customer_name = st.text_input(
    "Customer Name (Optional)",
    placeholder="Enter customer name",
    key="sales_customer_name",
)

st.markdown("#### Add Products")

product_labels = list(product_options.keys())

selected_products = st.multiselect(
    "Select products",
    options=product_labels,
    help="Select one or more products for this invoice.",
    key="sales_product_selection",
)

quantities = {}

for label in selected_products:
    product_id = product_options[label]

    with tenant_session() as session:
        product = session.get(Product, product_id)
        inventory = session.get(Inventory, product_id)

        available_stock = (
            inventory.quantity
            if inventory is not None
            else Decimal("0")
        )

        selling_price = (
            product.selling_price
            if product is not None
            else Decimal("0")
        )

    st.write(
        f"**{label}** — Available stock: {available_stock} | "
        f"Selling price: ₹{selling_price:.2f}"
    )

    quantities[str(product_id)] = st.number_input(
        f"Quantity for {label}",
        min_value=0.001,
        value=1.0,
        step=1.0,
        format="%.3f",
        key=f"quantity_{product_id}",
    )

if st.button(
    "Complete Sale",
    type="primary",
    width="stretch",
    key="complete_sales_invoice",
):

    if not selected_products:
        st.error("Select at least one product.")

    else:
        sale_items = [
            {
                "product_id": product_options[label],
                "quantity": Decimal(
                    str(quantities[str(product_options[label])])
                ),
            }
            for label in selected_products
        ]

        try:
            require_role("Admin", "Manager", "Staff")

            with tenant_session() as session:
                sale = create_sale(
                    session,
                    items=sale_items,
                    customer_name=customer_name or None,
                )

                invoice_number = sale.invoice_number
                invoice_total = sale.total_amount

            audit_action(
                "SALE_COMPLETED",
                f"invoice={invoice_number}; total={invoice_total}",
            )

            st.success(
                f"Sale completed successfully! Invoice: {invoice_number}"
            )

            st.metric(
                "Invoice Total",
                f"₹{invoice_total:,.2f}",
            )

            st.rerun()

        except PermissionError as exc:
            st.error(str(exc))

        except (
            SalesValidationError,
            SalesStockError,
            SalesProductNotFoundError,
        ) as exc:
            st.error(str(exc))

        except SalesError as exc:
            st.error(f"Unable to complete sale: {exc}")

        except SQLAlchemyError:
            st.error(
                "A database error occurred. "
                "The transaction may not have completed."
            )

# RECENT SALES
st.divider()
st.subheader("Recent Sales")

try:
    with tenant_session() as session:
        recent_sales = session.scalars(
            select(Sale)
            .order_by(desc(Sale.created_at))
            .limit(100)
        ).all()

        recent_rows = [
            {
                "Invoice": sale.invoice_number,
                "Customer": sale.customer_name or "Walk-in Customer",
                "Total": float(sale.total_amount),
                "Status": sale.status,
                "Date": sale.created_at,
            }
            for sale in recent_sales
        ]

    if recent_rows:
        recent_df = pd.DataFrame(recent_rows)

        st.dataframe(
            recent_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Total": st.column_config.NumberColumn(
                    format="₹%.2f"
                ),
            },
        )

    else:
        st.info("No sales recorded yet.")

except SQLAlchemyError:
    st.error("Unable to load recent sales.")



# INVOICE DETAILS

st.divider()
st.subheader("Invoice Details")

try:
    with tenant_session() as session:
        invoices = session.scalars(
            select(Sale).order_by(desc(Sale.created_at))
        ).all()

        invoice_options = {
            sale.invoice_number: sale.id
            for sale in invoices
        }

    if invoice_options:

        selected_invoice = st.selectbox(
            "Select invoice",
            options=list(invoice_options.keys()),
        )

        selected_sale_id = invoice_options[selected_invoice]

        with tenant_session() as session:
            sale = session.get(Sale, selected_sale_id)

            items = session.scalars(
                select(SaleItem)
                .where(SaleItem.sale_id == selected_sale_id)
                .order_by(SaleItem.id)
            ).all()

            invoice_rows = []

            for item in items:
                product = session.get(Product, item.product_id)

                invoice_rows.append(
                    {
                        "Product": (
                            product.name if product else "Unknown Product"
                        ),
                        "Quantity": float(item.quantity),
                        "Unit Price": float(item.unit_price),
                        "Line Total": float(item.line_total),
                    }
                )

            customer = sale.customer_name or "Walk-in Customer"
            invoice_total = sale.total_amount
            invoice_status = sale.status
            invoice_date = sale.created_at

        st.write(f"**Invoice:** {selected_invoice}")
        st.write(f"**Customer:** {customer}")
        st.write(f"**Date:** {invoice_date}")
        st.write(f"**Status:** {invoice_status}")

        if invoice_rows:
            st.dataframe(
                pd.DataFrame(invoice_rows),
                width="stretch",
                hide_index=True,
                column_config={
                    "Unit Price": st.column_config.NumberColumn(
                        format="₹%.2f"
                    ),
                    "Line Total": st.column_config.NumberColumn(
                        format="₹%.2f"
                    ),
                },
            )

        st.subheader(f"Invoice Total: ₹{invoice_total:,.2f}")

    else:
        st.info("Invoices will appear here after the first sale.")

except SQLAlchemyError:
    st.error("Unable to retrieve invoice details.")
