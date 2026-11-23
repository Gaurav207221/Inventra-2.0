import streamlit as st
import pandas as pd

from decimal import Decimal
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.product import Product
from models.inventory import Inventory
from services.product_service import (
    create_product,
    get_product_by_sku,
    get_product_by_barcode,
    list_products,
    update_product,
    ProductServiceError,
)

# PAGE CONFIGURATION
from ui.theme import apply_theme
from services.auth_service import require_auth, require_role, audit_action
from components.sidebar import render_sidebar
st.set_page_config(
    page_title="Products | Inventra",
    page_icon="📦",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()

st.title("📦 Product Management")
st.caption("Manage products, SKUs, barcodes, prices, and stock information.")



# DATABASE HELPERS
def fetch_products(search=None, category=None, active_only=True):
    """Retrieve products using a short-lived database session."""

    with tenant_session() as session:
        return list_products(
            session,
            search=search,
            category=category,
            active_only=active_only,
            limit=500,
        )


def fetch_product_details(product_id):
    """Fetch one product and its current inventory quantity."""

    with tenant_session() as session:
        product = session.get(Product, product_id)

        if product is None:
            return None

        inventory = session.get(Inventory, product_id)

        return {
            "id": product.id,
            "name": product.name,
            "sku": product.sku,
            "barcode": product.barcode,
            "description": product.description,
            "category": product.category,
            "unit": product.unit,
            "cost_price": product.cost_price,
            "selling_price": product.selling_price,
            "min_stock": product.min_stock,
            "max_stock": product.max_stock,
            "is_active": product.is_active,
            "quantity": inventory.quantity if inventory else Decimal("0"),
        }


# SUMMARY METRICS
try:
    with tenant_session() as session:
        total_products = session.scalar(
            select(Product.id).where(Product.is_active.is_(True))
        )

        total_active = len(
            session.scalars(
                select(Product.id).where(Product.is_active.is_(True))
            ).all()
        )

        total_inactive = len(
            session.scalars(
                select(Product.id).where(Product.is_active.is_(False))
            ).all()
        )

        total_categories = len(
            {
                category
                for category in session.scalars(
                    select(Product.category).where(
                        Product.is_active.is_(True),
                        Product.category.is_not(None),
                    )
                ).all()
            }
        )

    col1, col2, col3 = st.columns(3)

    col1.metric("Active Products", total_active)
    col2.metric("Inactive Products", total_inactive)
    col3.metric("Categories", total_categories)

except SQLAlchemyError:
    st.error(
        "Could not load product metrics. "
        "Initialize the database and check your connection."
    )
    st.stop()


st.divider()



# ADD PRODUCT

with st.expander("➕ Add New Product", expanded=False):

    with st.form("add_product_form", clear_on_submit=False):

        col1, col2 = st.columns(2)

        with col1:
            name = st.text_input("Product Name *")
            sku = st.text_input("SKU *")
            barcode = st.text_input("Barcode")
            category = st.text_input("Category")
            unit = st.text_input("Unit", value="pcs")

        with col2:
            cost_price = st.number_input(
                "Cost Price",
                min_value=0.0,
                value=0.0,
                step=1.0,
            )

            selling_price = st.number_input(
                "Selling Price",
                min_value=0.0,
                value=0.0,
                step=1.0,
            )

            min_stock = st.number_input(
                "Minimum Stock",
                min_value=0,
                value=5,
                step=1,
            )

            max_stock = st.number_input(
                "Maximum Stock",
                min_value=0,
                value=100,
                step=1,
            )

        description = st.text_area("Description")

        submitted = st.form_submit_button(
            "Create Product",
            type="primary",
            width="stretch",
        )

        if submitted:

            if not name.strip() or not sku.strip():
                st.error("Product Name and SKU are required.")

            elif max_stock < min_stock:
                st.error(
                    "Maximum stock cannot be less than minimum stock."
                )

            else:
                try:
                    require_role("Admin", "Manager")
                    with tenant_session() as session:
                        create_product(
                            session,
                            name=name,
                            sku=sku,
                            barcode=barcode or None,
                            description=description or None,
                            category=category or None,
                            unit=unit,
                            cost_price=Decimal(str(cost_price)),
                            selling_price=Decimal(str(selling_price)),
                            min_stock=int(min_stock),
                            max_stock=int(max_stock),
                        )

                    audit_action("PRODUCT_CREATED", f"SKU={sku.strip()}")
                    st.success(f"Product '{name.strip()}' created successfully.")
                    st.rerun()

                except PermissionError as exc:
                    st.error(str(exc))
                except ProductServiceError as exc:
                    st.error(str(exc))

                except SQLAlchemyError:
                    st.error(
                        "A database error occurred while creating the product."
                    )


# SEARCH AND FILTER
st.subheader("Product Catalogue")

filter_col1, filter_col2, filter_col3 = st.columns([2, 1, 1])

with filter_col1:
    search = st.text_input(
        "Search",
        placeholder="Enter product name, SKU, or barcode...",
    )

with filter_col2:
    category_filter = st.text_input(
        "Category Filter",
        placeholder="All categories",
    )

with filter_col3:
    show_inactive = st.checkbox("Show inactive products")

try:
    products = fetch_products(
        search=search or None,
        category=category_filter or None,
        active_only=not show_inactive,
    )

    if products:

        rows = []

        with tenant_session() as session:
            for product in products:
                inventory = session.get(Inventory, product.id)

                rows.append(
                    {
                        "ID": product.id,
                        "Product": product.name,
                        "SKU": product.sku,
                        "Barcode": product.barcode or "—",
                        "Category": product.category or "Uncategorized",
                        "Cost Price": float(product.cost_price),
                        "Selling Price": float(product.selling_price),
                        "Stock": float(
                            inventory.quantity if inventory else Decimal("0")
                        ),
                        "Min Stock": product.min_stock,
                        "Status": (
                            "Active" if product.is_active else "Inactive"
                        ),
                    }
                )

        df = pd.DataFrame(rows)

        st.dataframe(
            df,
            width="stretch",
            hide_index=True,
            column_config={
                "Cost Price": st.column_config.NumberColumn(
                    format="₹%.2f"
                ),
                "Selling Price": st.column_config.NumberColumn(
                    format="₹%.2f"
                ),
                "Stock": st.column_config.NumberColumn(
                    format="%.3f"
                ),
            },
        )

        st.caption(f"Showing {len(df)} product(s).")

    else:
        st.info("No products found. Add a product or change your filters.")

except SQLAlchemyError:
    st.error("Unable to load products from the database.")



# PRODUCT DETAILS
st.divider()
st.subheader("🔎 Product Details")

try:
    all_products = fetch_products(active_only=False)

    if all_products:
        product_options = {
            f"{product.name} | {product.sku} | ID {product.id}": product.id
            for product in all_products
        }

        selected_label = st.selectbox(
            "Select a product",
            options=list(product_options.keys()),
        )

        selected_id = product_options[selected_label]
        details = fetch_product_details(selected_id)

        if details:
            left, right = st.columns(2)

            with left:
                st.write(f"**Name:** {details['name']}")
                st.write(f"**SKU:** {details['sku']}")
                st.write(f"**Barcode:** {details['barcode'] or '—'}")
                st.write(f"**Category:** {details['category'] or '—'}")
                st.write(f"**Description:** {details['description'] or '—'}")

            with right:
                st.write(f"**Current Stock:** {details['quantity']}")
                st.write(f"**Unit:** {details['unit']}")
                st.write(f"**Cost Price:** ₹{details['cost_price']:.2f}")
                st.write(f"**Selling Price:** ₹{details['selling_price']:.2f}")
                st.write(f"**Minimum Stock:** {details['min_stock']}")
                st.write(
                    f"**Status:** {'Active' if details['is_active'] else 'Inactive'}"
                )

    else:
        st.info("Create your first product to view its details.")

except SQLAlchemyError:
    st.error("Unable to load product details.")



# LOOKUP BY SKU OR BARCODE

st.divider()
st.subheader("🏷️ Quick Product Lookup")

lookup_col1, lookup_col2 = st.columns(2)

with lookup_col1:
    lookup_sku = st.text_input("Find by SKU")

    if st.button("Search SKU", width="stretch"):
        try:
            with tenant_session() as session:
                product = get_product_by_sku(session, lookup_sku)

                st.success(
                    f"Found: {product.name} | SKU: {product.sku}"
                )

        except ProductServiceError as exc:
            st.error(str(exc))

        except SQLAlchemyError:
            st.error("Database error during SKU lookup.")

with lookup_col2:
    lookup_barcode = st.text_input("Find by Barcode")

    if st.button("Search Barcode", width="stretch"):
        try:
            with tenant_session() as session:
                product = get_product_by_barcode(
                    session,
                    lookup_barcode,
                )

                st.success(
                    f"Found: {product.name} | SKU: {product.sku}"
                )

        except ProductServiceError as exc:
            st.error(str(exc))

        except SQLAlchemyError:
            st.error("Database error during barcode lookup.")
