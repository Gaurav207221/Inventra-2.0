"""Admin-only user management for Inventra 2.0."""

import pandas as pd
import streamlit as st
from sqlalchemy import select

from services.auth_service import (
    ROLES,
    create_user,
    initialize_auth_tables,
    require_auth,
    set_user_active,
)
from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from models.user import User
from components.sidebar import render_sidebar
from ui.theme import apply_theme, page_header


st.set_page_config(
    page_title="User Management | Inventra",
    page_icon="👥",
    layout="wide",
)

# Reuse Inventra's shared colors, typography, buttons, and page spacing.
apply_theme()
require_auth(allowed_roles={"Admin"})
initialize_auth_tables()
render_sidebar()

current_user = st.session_state.get("inventra_user", {})
actor_id = current_user.get("id")
if not actor_id:
    st.error("Could not identify the signed-in administrator. Please sign in again.")
    st.stop()

# Read account information once for the overview and account table.
with tenant_session() as session:
    users = session.scalars(select(User).order_by(User.id.asc())).all()
    rows = [
        {
            "ID": user.id,
            "Username": user.username,
            "Role": user.role,
            "Status": "Active" if user.is_active else "Inactive",
            "Created": user.created_at.strftime("%Y-%m-%d %H:%M") if user.created_at else "—",
            "Last login": user.last_login_at.strftime("%Y-%m-%d %H:%M") if user.last_login_at else "Never",
        }
        for user in users
    ]

page_header(
    "ADMINISTRATION",
    "User Management",
    "Create accounts, assign roles, and control access to the Inventra workspace.",
)

st.write("")

total_users = len(rows)
active_users = sum(row["Status"] == "Active" for row in rows)
inactive_users = total_users - active_users

metric_cols = st.columns(3)
metric_cols[0].metric("TOTAL USERS", f"{total_users}")
metric_cols[1].metric("ACTIVE USERS", f"{active_users}")
metric_cols[2].metric("INACTIVE USERS", f"{inactive_users}")

st.divider()

create_tab, manage_tab = st.tabs(["＋  Create User", "👥  Existing Users"])

with create_tab:
    st.subheader("Create a new account")
    st.caption("New accounts are enabled immediately. Choose the role that matches the user's responsibilities.")

    with st.container(border=True):
        with st.form("create_inventra_user", clear_on_submit=True):
            left, right = st.columns(2)
            with left:
                username = st.text_input(
                    "Username",
                    max_chars=80,
                    help="Must contain at least 3 characters.",
                )
                role = st.selectbox(
                        "Role",
                        options=["Staff", "Manager"],
                        index=0,
                    )
            with right:
                password = st.text_input(
                    "Temporary password",
                    type="password",
                    help="Use at least 12 characters.",
                )
                confirm_password = st.text_input("Confirm password", type="password")

            st.caption("The user will sign in through the main Inventra login page.")
            submitted = st.form_submit_button(
                "Create user",
                type="primary",
                width="stretch",
            )

    if submitted:
        if password != confirm_password:
            st.error("Passwords do not match.")
        else:
            try:
                new_id = create_user(username, password, role, actor_id)
                st.success(f"User account created successfully (ID: {new_id}).")
                st.info(
                    "Share the credentials securely with the new user. "
                    "They can sign in using the main Inventra login page."
                )
                st.rerun()
            except (ValueError, PermissionError) as exc:
                st.error(str(exc))
            except Exception:
                st.error(
                    "The account could not be created due to a database error. "
                    "Check the application logs."
                )

with manage_tab:
    st.subheader("Existing accounts")
    st.caption("Review account roles and status. Only an Admin can make account status changes.")

    if rows:
        display_cols = [
            "ID",
            "Username",
            "Role",
            "Status",
            "Created",
            "Last login",
        ]
        st.dataframe(
            pd.DataFrame(rows)[display_cols],
            width="stretch",
            hide_index=True,
        )

        choices = {
            f'{row["Username"]} (ID {row["ID"]}) — {row["Status"]}': row
            for row in rows
        }
        selected_label = st.selectbox("Select account to update", list(choices.keys()))
        selected = choices[selected_label]

        detail_col, status_col = st.columns(2)
        with detail_col:
            st.markdown("**Selected account**")
            st.write(selected["Username"])
            st.caption(f'Role: {selected["Role"]}')
        with status_col:
            st.markdown("**Account status**")
            st.write(selected["Status"])

        is_active = selected["Status"] == "Active"
        action_label = "Deactivate account" if is_active else "Activate account"

        with st.form("toggle_user_status"):
            confirm_action = st.checkbox(
                f"Confirm: {action_label.lower()} for {selected['Username']}"
            )
            action_submitted = st.form_submit_button(
                action_label,
                width="stretch",
            )

        if action_submitted:
            if not confirm_action:
                st.warning("Tick the confirmation box before changing account status.")
            else:
                try:
                    set_user_active(selected["ID"], not is_active, actor_id)
                    st.success(f'Account {selected["Username"]} updated.')
                    st.rerun()
                except (ValueError, PermissionError) as exc:
                    st.error(str(exc))
    else:
        st.info("No user accounts found.")
