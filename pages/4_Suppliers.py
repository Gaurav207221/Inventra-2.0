import pandas as pd
import streamlit as st
from sqlalchemy import func, select
from components.sidebar import render_sidebar
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.supplier import Supplier
from services.supplier_service import (
    SupplierError,
    create_supplier,
    list_suppliers,
    update_supplier,
    deactivate_supplier,
)

from ui.theme import apply_theme
from services.auth_service import require_auth, require_role
st.set_page_config(
    page_title="Suppliers | Inventra",
    page_icon="🏢",
    layout="wide",
)

apply_theme()
require_auth()
render_sidebar()

st.title("🏢 Supplier Management")
st.caption(
    "Register suppliers, manage contact details, and maintain supplier records."
)

# Dashboard metrics

with tenant_session() as session:
    total_suppliers = session.scalar(
        select(func.count(Supplier.id))
    ) or 0

    active_suppliers = session.scalar(
        select(func.count(Supplier.id)).where(
            Supplier.is_active.is_(True)
        )
    ) or 0

    inactive_suppliers = total_suppliers - active_suppliers

col1, col2, col3 = st.columns(3)

col1.metric("Total Suppliers", total_suppliers)
col2.metric("Active Suppliers", active_suppliers)
col3.metric("Inactive Suppliers", inactive_suppliers)

st.divider()


# Register supplier
st.subheader("Register a Supplier")

with st.form("create_supplier_form", clear_on_submit=True):
    name = st.text_input("Supplier Name *")
    contact_person = st.text_input("Contact Person")
    email = st.text_input("Email Address")
    phone = st.text_input("Phone Number")
    tax_id = st.text_input("Tax ID / GSTIN")
    address = st.text_area("Address")

    submitted = st.form_submit_button(
        "Add Supplier",
        type="primary",
        width="stretch",
    )

    if submitted:
        try:
            require_role("Admin", "Manager")
            with tenant_session() as session:
                supplier = create_supplier(
                    session=session,
                    name=name,
                    contact_person=contact_person,
                    email=email,
                    phone=phone,
                    address=address,
                    tax_id=tax_id,
                )

                st.success(
                    f"Supplier '{supplier.name}' added successfully. "
                    f"Supplier ID: {supplier.id}"
                )

                st.rerun()

        except SupplierError as exc:
            st.error(str(exc))

        except PermissionError as exc:
            st.error(str(exc))

        except Exception:
            st.error(
                "An unexpected error occurred while saving the supplier. "
                "Check the terminal for details."
            )

st.divider()

# Search suppliers
st.subheader("Supplier Directory")

search = st.text_input(
    "Search suppliers",
    placeholder="Search by name, contact person, email, or phone",
)

active_only = st.checkbox(
    "Show active suppliers only",
    value=False,
)

with tenant_session() as session:
    suppliers = list_suppliers(
        session,
        search=search,
        active_only=active_only,
    )

if not suppliers:
    st.info(
        "No suppliers found. Register a supplier above to get started."
    )
else:
    rows = []

    for supplier in suppliers:
        rows.append(
            {
                "Supplier ID": supplier.id,
                "Supplier Name": supplier.name,
                "Contact Person": supplier.contact_person or "—",
                "Email": supplier.email or "—",
                "Phone": supplier.phone or "—",
                "Tax ID": supplier.tax_id or "—",
                "Status": (
                    "Active" if supplier.is_active else "Inactive"
                ),
            }
        )

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index=True,
    )

st.divider()


# Edit or deactivate supplier
st.subheader("Manage Supplier")

with tenant_session() as session:
    all_suppliers = list_suppliers(session)

if not all_suppliers:
    st.info("Add a supplier before using this section.")
else:
    supplier_options = {
        f"{supplier.id} — {supplier.name}": supplier.id
        for supplier in all_suppliers
    }

    selected_label = st.selectbox(
        "Select supplier",
        options=list(supplier_options.keys()),
    )

    selected_id = supplier_options[selected_label]

    with tenant_session() as session:
        selected = session.get(Supplier, selected_id)

        supplier_data = {
            "name": selected.name,
            "contact_person": selected.contact_person or "",
            "email": selected.email or "",
            "phone": selected.phone or "",
            "address": selected.address or "",
            "tax_id": selected.tax_id or "",
            "is_active": selected.is_active,
        }

    with st.form("update_supplier_form"):
        updated_name = st.text_input(
            "Supplier Name",
            value=supplier_data["name"],
        )
        updated_contact = st.text_input(
            "Contact Person",
            value=supplier_data["contact_person"],
        )
        updated_email = st.text_input(
            "Email Address",
            value=supplier_data["email"],
        )
        updated_phone = st.text_input(
            "Phone Number",
            value=supplier_data["phone"],
        )
        updated_tax_id = st.text_input(
            "Tax ID / GSTIN",
            value=supplier_data["tax_id"],
        )
        updated_address = st.text_area(
            "Address",
            value=supplier_data["address"],
        )

        save_changes = st.form_submit_button(
            "Save Changes",
            type="primary",
        )

        if save_changes:
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    update_supplier(
                        session=session,
                        supplier_id=selected_id,
                        name=updated_name,
                        contact_person=updated_contact,
                        email=updated_email,
                        phone=updated_phone,
                        address=updated_address,
                        tax_id=updated_tax_id,
                    )

                st.success("Supplier updated successfully.")
                st.rerun()

            except SupplierError as exc:
                st.error(str(exc))

            except PermissionError as exc:
                st.error(str(exc))

            except Exception:
                st.error(
                    "An unexpected error occurred while updating the supplier."
                )

    if supplier_data["is_active"]:
        if st.button(
            "Deactivate Supplier",
            type="secondary",
            key=f"deactivate_{selected_id}",
        ):
            try:
                require_role("Admin", "Manager")
                with tenant_session() as session:
                    deactivate_supplier(session, selected_id)

                st.success("Supplier deactivated successfully.")
                st.rerun()

            except SupplierError as exc:
                st.error(str(exc))

            except PermissionError as exc:
                st.error(str(exc))

            except Exception:
                st.error(
                    "An unexpected error occurred while deactivating the supplier."
                )
    else:
        st.warning(
            "This supplier is inactive. Reactivation is not yet implemented."
        )
