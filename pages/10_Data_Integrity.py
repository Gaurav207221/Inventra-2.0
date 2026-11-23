"""Read-only database integrity dashboard for Inventra 2.0."""
import pandas as pd
import streamlit as st

from database.connection import SessionLocal
from services.tenant_scope import tenant_session
from services.data_integrity_service import run_data_integrity_check
from components.sidebar import render_sidebar
from ui.theme import apply_theme
from services.auth_service import require_auth
st.set_page_config(
    page_title="Data Integrity | Inventra",
    page_icon="🛡️",
    layout="wide",
)

apply_theme()
require_auth(allowed_roles={"Admin"})
render_sidebar()

st.title("🛡️ Data Integrity")
st.caption(
    "Read-only diagnostics for SQLite integrity, foreign keys, inventory ledger "
    "reconciliation, sales lines, and purchase-order quantities. This page never "
    "repairs or changes records."
)

if st.button("Run integrity checks", type="primary"):
    st.session_state["inventra_integrity_run"] = True

if not st.session_state.get("inventra_integrity_run", True):
    st.info("Select **Run integrity checks** to inspect the current database.")
    st.stop()

try:
    with st.spinner("Checking database and cross-module data consistency..."):
        with tenant_session() as session:
            report = run_data_integrity_check(session)
except Exception as exc:
    st.error(
        f"Integrity checks could not complete: {type(exc).__name__}: {exc}"
    )
    st.stop()

summary = report["summary"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Checks run", summary["checks_run"])
c2.metric("Issues found", summary["issue_count"])
c3.metric("Products checked", summary["products_checked"])
c4.metric("Critical issues", summary["severity_counts"]["CRITICAL"])

if report["ok"]:
    st.success("No critical or high-severity integrity issues were detected.")
else:
    st.error(
        "Integrity issues require review. Do not rely on affected inventory or "
        "replenishment recommendations until they have been investigated."
    )

st.subheader("Check results")
check_rows = []
for name, result in report["checks"].items():
    passed = result.get("passed")
    status = "PASS" if passed is True else "FAIL" if passed is False else "SKIPPED"
    detail = result.get("detail")
    if detail is None:
        detail = f"{result.get('violations', 0)} violation(s)"
    check_rows.append({"Check": name.replace("_", " ").title(), "Status": status, "Details": str(detail)})
st.dataframe(pd.DataFrame(check_rows), width="stretch", hide_index=True)

st.subheader("Issues")
if report["issues"]:
    issues_df = pd.DataFrame([
        {
            "Severity": item["severity"],
            "Code": item["code"],
            "Message": item["message"],
            "Context": str(item.get("context", {})),
        }
        for item in report["issues"]
    ])
    st.dataframe(issues_df, width="stretch", hide_index=True)
else:
    st.info("No data-integrity issues were detected by the configured checks.")

st.caption(
    "These checks are diagnostic, not a substitute for backups, access controls, "
    "deployment hardening, or a documented recovery plan."
)
