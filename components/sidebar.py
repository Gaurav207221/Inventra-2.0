"""Shared Inventra sidebar branding and navigation."""

import html

import streamlit as st

from database.connection import SessionLocal
from models.user import User
from models.audit_log import AuditLog


def render_sidebar() -> None:
    """Render the shared Inventra sidebar and account controls."""
    with st.sidebar:
        st.markdown(
            """
            <div class="inv-sidebar-brand">
                <div class="inv-sidebar-brand-title">
                    <span class="inv-sidebar-brand-symbol">◇</span> INVENTRA
                </div>
                <div class="inv-sidebar-brand-subtitle">INVENTORY INTELLIGENCE</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()
        st.caption("NAVIGATION")

        links = [
            ("app.py", "Overview", "🏠"),
            ("pages/1_Products.py", "Products", "📦"),
            ("pages/2_Inventory.py", "Inventory", "📊"),
            ("pages/3_Sales.py", "Sales", "🛒"),
            ("pages/4_Suppliers.py", "Suppliers", "🚚"),
            ("pages/5_Purchase_Orders.py", "Purchase Orders", "🧾"),
            ("pages/6_Forecasting.py", "Forecast", "📈"),
            ("pages/9_Inventory_Intelligence.py", "Inventory Intelligence", "🧠"),
            ("pages/12_Business_Recommendations.py", "Business Recommendations", "💡"),
            ("pages/7_AI_Copilot.py", "AI Copilot", "🤖"),
            ("pages/8_Reports.py", "Reports", "📄"),
            ("pages/10_Data_Integrity.py", "Data Integrity", "🛡️"),
        ]

        user = st.session_state.get("inventra_user")
        if user and user.get("role") == "Admin":
            links.append(("pages/11_User_Management.py", "User Management", "👥"))

        for page, label, icon in links:
            st.page_link(page, label=label, icon=icon, width="stretch")

        if user:
            username = html.escape(str(user.get("username") or "Signed-in user"))
            role = html.escape(str(user.get("role") or "User"))
            st.divider()
            st.markdown(
                f"""
                <div class="inv-sidebar-account">
                    <div class="inv-sidebar-account-label">SIGNED IN</div>
                    <div class="inv-sidebar-account-name">{username}</div>
                    <div class="inv-sidebar-account-role">{role}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("↪  Log out", key="inventra_sidebar_logout", width="stretch"):
                with SessionLocal() as session:
                    db_user = session.get(User, user["id"])
                    if db_user:
                        session.add(
                            AuditLog(
                                user_id=db_user.id,
                                username=db_user.username,
                                action="LOGOUT",
                            )
                        )
                        session.commit()
                st.session_state.pop("inventra_user", None)
                st.session_state.pop("inventra_login_at", None)
                st.rerun()

        st.markdown(
            """
            <div class="inv-sidebar-footer">
                <strong>INVENTRA 2.0</strong>
                <span>Inventory Control Center</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
