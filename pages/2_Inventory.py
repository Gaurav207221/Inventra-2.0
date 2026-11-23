import streamlit as st
import pandas as pd

from decimal import Decimal
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.product import Product
from models.inventory import Inventory, InventoryMovement
from services.inventory_service import (
    receive_stock,
    remove_stock,
    adjust_stock,
    get_stock_movements,
    InventoryError,
    ProductNotFoundError,
)
from ui.theme import apply_theme
from services.auth_service import require_auth, require_role, audit_action

st.set_page_config(
    page_title="Inventory | Inventra",
    page_icon="📊",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()
st.title("📊 Inventory Management")
st.caption("Monitor stock levels and record inventory movements.")



# LOAD PRODUCTS

try:
    with tenant_session() as session:
        products = session.scalars(
            select(Product)
            .where(Product.is_active.is_(True))
            .order_by(Product.name)
        ).all()

        product_options = {
            f"{product.name} | {product.sku}": product.id
            for product in products
        }

except SQLAlchemyError:
    st.error("Unable to load products.")
    st.stop()


if not product_options:
    st.warning("No active products found. Add a product first.")
    st.stop()



# INVENTORY SUMMARY

try:
    with tenant_session() as session:
        inventory_rows = session.execute(
            select(
                Product.id,
                Product.name,
                Product.sku,
                Product.category,
                Product.min_stock,
                Inventory.quantity,
            )
            .join(
                Inventory,
                Inventory.product_id == Product.id,
                isouter=True,
            )
            .where(Product.is_active.is_(True))
        ).all()

    inventory_data = []

    for row in inventory_rows:
        quantity = (
            Decimal(str(row.quantity))
            if row.quantity is not None
            else Decimal("0")
        )

        inventory_data.append(
            {
                "Product ID": row.id,
                "Product": row.name,
                "SKU": row.sku,
                "Category": row.category or "Uncategorized",
                "Stock": float(quantity),
                "Minimum Stock": row.min_stock,
                "Status": (
                    "Out of Stock"
                    if quantity == 0
                    else "Low Stock"
                    if quantity < row.min_stock
                    else "Healthy"
                ),
            }
        )

    inventory_df = pd.DataFrame(inventory_data)

    total_products = len(inventory_df)

    low_stock_count = (
        (inventory_df["Stock"] < inventory_df["Minimum Stock"]).sum()
        if total_products
        else 0
    )

    out_of_stock_count = (
        (inventory_df["Stock"] == 0).sum()
        if total_products
        else 0
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Products Tracked", total_products)
    col2.metric("Low Stock", int(low_stock_count))
    col3.metric("Out of Stock", int(out_of_stock_count))

except SQLAlchemyError:
    st.error("Unable to calculate inventory summary.")
    st.stop()


st.divider()



# STOCK OPERATIONS
st.subheader("Stock Operations")

selected_label = st.selectbox(
    "Select Product",
    options=list(product_options.keys()),
)

selected_product_id = product_options[selected_label]

with tenant_session() as session:
    selected_product = session.get(Product, selected_product_id)
    inventory = session.get(Inventory, selected_product_id)

    current_stock = (
        inventory.quantity
        if inventory is not None
        else Decimal("0")
    )

st.info(f"Current stock: **{current_stock}**")


tab_receive, tab_remove, tab_adjust = st.tabs(
    ["📥 Receive Stock", "📤 Remove Stock", "⚙️ Adjust Stock"]
)


with tab_receive:
    with st.form("receive_stock_form"):
        receive_quantity = st.number_input(
            "Quantity to receive",
            min_value=0.001,
            value=1.0,
            step=1.0,
            format="%.3f",
        )

        receive_reason = st.text_input(
            "Reason",
            value="Stock received",
        )

        receive_submit = st.form_submit_button(
            "Receive Stock",
            type="primary",
        )

        if receive_submit:
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    new_balance = receive_stock(
                        session,
                        selected_product_id,
                        Decimal(str(receive_quantity)),
                        reason=receive_reason,
                    )

                st.success(
                    f"Stock received successfully. New balance: {new_balance}"
                )
                audit_action("STOCK_RECEIVED", f"product_id={selected_product_id}; reason={receive_reason}")
                st.rerun()

            except PermissionError as exc:
                st.error(str(exc))
            except (InventoryError, ProductNotFoundError) as exc:
                st.error(str(exc))

            except SQLAlchemyError:
                st.error("A database error occurred while receiving stock.")


with tab_remove:
    with st.form("remove_stock_form"):
        remove_quantity = st.number_input(
            "Quantity to remove",
            min_value=0.001,
            value=1.0,
            step=1.0,
            format="%.3f",
        )

        remove_reason = st.text_input(
            "Reason",
            value="Stock removed",
        )

        remove_submit = st.form_submit_button(
            "Remove Stock",
            type="primary",
        )

        if remove_submit:
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    new_balance = remove_stock(
                        session,
                        selected_product_id,
                        Decimal(str(remove_quantity)),
                        reason=remove_reason,
                    )

                st.success(
                    f"Stock removed successfully. New balance: {new_balance}"
                )
                audit_action("STOCK_REMOVED", f"product_id={selected_product_id}; reason={remove_reason}")
                st.rerun()

            except PermissionError as exc:
                st.error(str(exc))
            except (InventoryError, ProductNotFoundError) as exc:
                st.error(str(exc))

            except SQLAlchemyError:
                st.error("A database error occurred while removing stock.")


with tab_adjust:
    with st.form("adjust_stock_form"):
        adjusted_quantity = st.number_input(
            "Set actual stock quantity",
            min_value=0.0,
            value=float(current_stock),
            step=1.0,
            format="%.3f",
        )

        adjustment_reason = st.text_input(
            "Adjustment reason",
            value="Physical stock count correction",
        )

        adjust_submit = st.form_submit_button(
            "Save Adjustment",
            type="primary",
        )

        if adjust_submit:
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    new_balance = adjust_stock(
                        session,
                        selected_product_id,
                        Decimal(str(adjusted_quantity)),
                        reason=adjustment_reason,
                    )

                st.success(
                    f"Stock adjusted successfully. New balance: {new_balance}"
                )
                audit_action("STOCK_ADJUSTED", f"product_id={selected_product_id}; reason={adjustment_reason}")
                st.rerun()

            except PermissionError as exc:
                st.error(str(exc))
            except (InventoryError, ProductNotFoundError) as exc:
                st.error(str(exc))

            except SQLAlchemyError:
                st.error("A database error occurred during adjustment.")



# INVENTORY TABLE
st.divider()
st.subheader("Current Inventory")

st.dataframe(
    inventory_df,
    width="stretch",
    hide_index=True,
)



# STOCK MOVEMENT HISTORY
st.divider()
st.subheader("Stock Movement History")

try:
    with tenant_session() as session:
        movements = get_stock_movements(
            session,
            selected_product_id,
            limit=100,
        )

    if movements:
        movement_rows = [
            {
                "Date": movement.created_at,
                "Movement": movement.movement_type,
                "Quantity Change": float(movement.quantity_delta),
                "Balance After": float(movement.balance_after),
                "Reason": movement.reason or "—",
            }
            for movement in movements
        ]

        movement_df = pd.DataFrame(movement_rows)

        st.dataframe(
            movement_df,
            width="stretch",
            hide_index=True,
        )

    else:
        st.info("No stock movements recorded for this product yet.")

except (InventoryError, ProductNotFoundError) as exc:
    st.error(str(exc))

except SQLAlchemyError:
    st.error("Unable to load stock movement history.")
