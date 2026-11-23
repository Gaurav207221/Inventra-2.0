import pandas as pd
import streamlit as st
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import selectinload
from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.product import Product
from models.supplier import Supplier
from models.purchase_order import PurchaseOrder, PurchaseOrderItem

from services.purchase_order_service import (
    PurchaseOrderError,
    create_purchase_order,
    list_purchase_orders,
    place_purchase_order,
    receive_purchase_order_items,
)

from ui.theme import apply_theme
from services.auth_service import require_auth, require_role
st.set_page_config(
    page_title="Purchase Orders | Inventra",
    page_icon="📦",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()

st.title("📦 Purchase Order Management")
st.caption(
    "Create supplier orders, track deliveries, and receive stock into inventory."
)


# Dashboard metrics
with tenant_session() as session:
    total_orders = session.scalar(
        select(func.count(PurchaseOrder.id))
    ) or 0

    draft_orders = session.scalar(
        select(func.count(PurchaseOrder.id)).where(
            PurchaseOrder.status == "DRAFT"
        )
    ) or 0

    outstanding_orders = session.scalar(
        select(func.count(PurchaseOrder.id)).where(
            PurchaseOrder.status.in_(
                ["ORDERED", "PARTIALLY_RECEIVED"]
            )
        )
    ) or 0

    received_orders = session.scalar(
        select(func.count(PurchaseOrder.id)).where(
            PurchaseOrder.status == "RECEIVED"
        )
    ) or 0

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Orders", total_orders)
col2.metric("Draft Orders", draft_orders)
col3.metric("Awaiting Stock", outstanding_orders)
col4.metric("Completed Orders", received_orders)

st.divider()


# Create purchase order
with tenant_session() as session:
    suppliers = list(
        session.scalars(
            select(Supplier)
            .where(Supplier.is_active.is_(True))
            .order_by(Supplier.name)
        ).all()
    )
    products = list(
        session.scalars(
            select(Product)
            .where(Product.is_active.is_(True))
            .order_by(Product.name)
        ).all()
    )

if not suppliers:
    st.warning("Add an active supplier before creating a purchase order.")
elif not products:
    st.warning("Add at least one active product before creating a purchase order.")
else:
    supplier_options = {
        f"{supplier.name} (ID: {supplier.id})": supplier.id
        for supplier in suppliers
    }
    product_options = {
        f"{product.name} | SKU: {product.sku} | ID: {product.id}": product.id
        for product in products
    }
    products_by_id = {product.id: product for product in products}

    supplier_label = st.selectbox(
        "Supplier *",
        options=list(supplier_options.keys()),
        key="po_supplier_selection",
    )

    # Keep product selection outside the form so the page reruns
    # and quantity/cost fields appear as soon as products are selected.
    selected_product_labels = st.multiselect(
        "Select products *",
        options=list(product_options.keys()),
        help="Select products to display their quantity and cost fields.",
        key="po_product_selection",
    )

    if selected_product_labels:
        st.markdown("### Order Items")
        st.caption(
            "Enter the quantity and purchase cost for every product "
            "before creating the purchase order."
        )

        order_items = []
        with st.form("create_purchase_order_form"):
            for label in selected_product_labels:
                product_id = product_options[label]
                product = products_by_id[product_id]

                st.markdown(f"**{product.name}** — SKU: `{product.sku}`")
                qty_col, cost_col = st.columns(2)

                quantity = qty_col.number_input(
                    f"Quantity — {product.name}",
                    min_value=0.001,
                    value=1.0,
                    step=1.0,
                    format="%.3f",
                    key=f"po_qty_{product_id}",
                )

                default_cost = max(0.0, float(product.cost_price or 0))
                unit_cost = cost_col.number_input(
                    f"Unit cost — {product.name}",
                    min_value=0.0,
                    value=default_cost,
                    step=1.0,
                    format="%.2f",
                    key=f"po_cost_{product_id}",
                )

                order_items.append({
                    "product_id": product_id,
                    "quantity": quantity,
                    "unit_cost": unit_cost,
                })

            estimated_total = sum(
                Decimal(str(item["quantity"])) * Decimal(str(item["unit_cost"]))
                for item in order_items
            )
            st.info(f"Estimated order total: ₹{estimated_total:,.2f}")

            notes = st.text_area(
                "Order Notes",
                placeholder="Optional delivery instructions or remarks",
                key="po_order_notes",
            )
            create_submitted = st.form_submit_button(
                "Create Draft Purchase Order",
                type="primary",
                width="stretch",
            )

        if create_submitted:
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    order = create_purchase_order(
                        session=session,
                        supplier_id=supplier_options[supplier_label],
                        items=order_items,
                        notes=notes,
                    )
                    order_number = order.order_number

                st.success(
                    f"Draft purchase order {order_number} created successfully. "
                    "Review it below before placing the order."
                )
                st.rerun()
            except PurchaseOrderError as exc:
                st.error(str(exc))
            except PermissionError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.error(
                    "Could not create the purchase order. "
                    "Check the VS Code terminal for details."
                )
                print(f"Purchase order creation error: {exc}")
    else:
        st.info(
            "Select one or more products above to enter quantities and unit costs."
        )

st.divider()

# Purchase order history
st.subheader("Purchase Order History")

status_filter = st.selectbox(
    "Filter by status",
    [
        "ALL",
        "DRAFT",
        "ORDERED",
        "PARTIALLY_RECEIVED",
        "RECEIVED",
    ],
)

with tenant_session() as session:
    statement = (
        select(PurchaseOrder)
        .options(selectinload(PurchaseOrder.supplier))
        .order_by(
            PurchaseOrder.created_at.desc(),
            PurchaseOrder.id.desc(),
        )
    )

    if status_filter != "ALL":
        statement = statement.where(
            PurchaseOrder.status == status_filter
        )

    orders = list(session.scalars(statement).all())

    order_rows = [
        {
            "Order ID": order.id,
            "Order Number": order.order_number,
            "Supplier": order.supplier.name,
            "Date": (
                order.created_at.strftime("%Y-%m-%d %H:%M")
                if order.created_at
                else "—"
            ),
            "Status": order.status,
            "Total (₹)": float(order.total_amount),
        }
        for order in orders
    ]

if order_rows:
    st.dataframe(
        pd.DataFrame(order_rows),
        width="stretch",
        hide_index=True,
    )
else:
    st.info("No purchase orders found for this filter.")

st.divider()


# Order actions
st.subheader("Manage Purchase Order")

with tenant_session() as session:
    manageable_orders = list(
        session.scalars(
            select(PurchaseOrder)
            .options(
                selectinload(PurchaseOrder.supplier),
                selectinload(PurchaseOrder.items)
                .selectinload(PurchaseOrderItem.product),
            )
            .order_by(PurchaseOrder.id.desc())
        ).all()
    )

if not manageable_orders:
    st.info("Create a purchase order to manage it here.")

else:
    order_options = {
        (
            f"{order.order_number} | "
            f"{order.supplier.name} | "
            f"{order.status}"
        ): order.id
        for order in manageable_orders
    }

    selected_order_label = st.selectbox(
        "Select an order",
        options=list(order_options.keys()),
    )

    selected_order_id = order_options[selected_order_label]

    # Copy the required information while the session is open.
    with tenant_session() as session:
        selected_order = session.scalar(
            select(PurchaseOrder)
            .options(
                selectinload(PurchaseOrder.supplier),
                selectinload(PurchaseOrder.items)
                .selectinload(PurchaseOrderItem.product),
            )
            .where(PurchaseOrder.id == selected_order_id)
        )

        order_data = {
            "id": selected_order.id,
            "number": selected_order.order_number,
            "supplier": selected_order.supplier.name,
            "status": selected_order.status,
            "total": selected_order.total_amount,
            "notes": selected_order.notes,
            "items": [
                {
                    "item_id": item.id,
                    "product_id": item.product_id,
                    "product_name": item.product.name,
                    "sku": item.product.sku,
                    "quantity": Decimal(str(item.quantity)),
                    "received": Decimal(str(item.received_quantity)),
                    "unit_cost": Decimal(str(item.unit_cost)),
                    "line_total": Decimal(str(item.line_total)),
                }
                for item in selected_order.items
            ],
        }

    st.markdown(f"### {order_data['number']}")
    st.write(f"**Supplier:** {order_data['supplier']}")
    st.write(f"**Status:** {order_data['status']}")
    st.write(f"**Order total:** ₹{order_data['total']:,.2f}")

    if order_data["notes"]:
        st.write(f"**Notes:** {order_data['notes']}")

    item_rows = []

    for item in order_data["items"]:
        remaining = item["quantity"] - item["received"]

        item_rows.append(
            {
                "Product": item["product_name"],
                "SKU": item["sku"],
                "Ordered": float(item["quantity"]),
                "Received": float(item["received"]),
                "Remaining": float(remaining),
                "Unit Cost (₹)": float(item["unit_cost"]),
                "Line Total (₹)": float(item["line_total"]),
            }
        )

    st.dataframe(
        pd.DataFrame(item_rows),
        width="stretch",
        hide_index=True,
    )


    # Place a draft order

    if order_data["status"] == "DRAFT":
        st.warning(
            "This order is a draft. Placing it will allow stock receiving."
        )

        if st.button(
            "Place Purchase Order",
            type="primary",
            key=f"place_{selected_order_id}",
        ):
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    place_purchase_order(
                        session,
                        selected_order_id,
                    )

                st.success("Purchase order placed successfully.")
                st.rerun()

            except PurchaseOrderError as exc:
                st.error(str(exc))

            except PermissionError as exc:
                st.error(str(exc))

            except Exception:
                st.error(
                    "Could not place the purchase order. "
                    "Check the terminal for details."
                )


    # Receive stock

    elif order_data["status"] in (
        "ORDERED",
        "PARTIALLY_RECEIVED",
    ):
        st.markdown("### Receive Delivery")
        st.caption(
            "Enter the quantities received in this delivery. "
            "Leave quantities at zero for products not delivered."
        )

        with st.form(
            f"receive_form_{selected_order_id}"
        ):
            receipt_items = []

            for item in order_data["items"]:
                remaining = item["quantity"] - item["received"]

                if remaining <= 0:
                    st.write(
                        f"**{item['product_name']}** — Fully received"
                    )
                    continue

                received_now = st.number_input(
                    (
                        f"Receive now — {item['product_name']} "
                        f"(remaining: {remaining})"
                    ),
                    min_value=0.0,
                    max_value=float(remaining),
                    value=0.0,
                    step=1.0,
                    format="%.3f",
                    key=f"receive_{selected_order_id}_{item['item_id']}",
                )

                if received_now > 0:
                    receipt_items.append(
                        {
                            "item_id": item["item_id"],
                            "quantity": received_now,
                        }
                    )

            receive_submitted = st.form_submit_button(
                "Confirm Stock Receipt",
                type="primary",
                width="stretch",
            )

            if receive_submitted:
                if not receipt_items:
                    st.error(
                        "Enter a positive received quantity for at least one item."
                    )
                else:
                    try:
                        require_role("Admin", "Manager")
                        with tenant_session() as session:
                            updated_order = receive_purchase_order_items(
                                session=session,
                                order_id=selected_order_id,
                                received_items=receipt_items,
                            )

                            updated_status = updated_order.status

                        st.success(
                            "Stock receipt recorded successfully. "
                            f"Order status: {updated_status}"
                        )
                        st.rerun()

                    except PurchaseOrderError as exc:
                        st.error(str(exc))

                    except PermissionError as exc:
                        st.error(str(exc))

                    except Exception:
                        st.error(
                            "Could not record the stock receipt. "
                            "Check the VS Code terminal for details."
                        )

    elif order_data["status"] == "RECEIVED":
        st.success("All items in this purchase order have been received.")
