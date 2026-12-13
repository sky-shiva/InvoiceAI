"""SmartInvoice AI - Enterprise Banking Invoice & Work Order Verification Workspace."""

from __future__ import annotations

import streamlit as st

from config.settings import get_settings
from src.db.database import get_db_manager
from src.db.repositories import seed_sample_data
from src.services.pipeline import VerificationPipeline
from src.ui.pages_core import (
    render_dashboard,
    render_invoice_processing,
    render_work_order_management,
)
from src.ui.pages_review import (
    render_audit_logs,
    render_classification_results,
    render_comparison,
    render_email_automation,
    render_excel_reports,
)
from src.ui.styles import inject_styles

st.set_page_config(
    page_title="SmartInvoice AI | Enterprise Verification",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_styles()


@st.cache_resource
def init_app_resources(_cache_version: str = "v2_guardrails"):
    settings = get_settings()
    settings.ensure_directories()
    db = get_db_manager(settings.database_path)
    seed_sample_data(db)
    pipeline = VerificationPipeline(db=db, settings=settings)
    return settings, db, pipeline


settings, db, pipeline = init_app_resources()
if not hasattr(pipeline, "guardrails"):
    st.cache_resource.clear()
    st.rerun()

NAV_SECTIONS = [
    "Dashboard",
    "Invoice Processing",
    "Work Order Management",
    "Invoice vs Work Order Comparison",
    "Classification Results",
    "Excel Reports",
    "Email Automation",
    "Audit Logs",
]

with st.sidebar:
    st.markdown("### 🏦 SmartInvoice AI")
    st.caption("UC05 — Intelligent Invoice & Work Order Verification")
    section = st.radio("Navigation", NAV_SECTIONS, index=0)

    st.divider()
    st.markdown("**Administrator Controls**")
    auto_send_email = st.toggle(
        "Enable Automatic Email Sending",
        value=settings.email_auto_send_enabled,
        help="Safe default is OFF (preview only). Turn ON to allow automatic dispatch on processing.",
    )
    st.caption(f"Email Provider: `{settings.email_provider}`")
    st.caption(f"Ollama Model: `{settings.ollama_model}`")
    guardrails_mode = getattr(
        getattr(pipeline, "guardrails", None),
        "engine_mode",
        "deterministic_colang_policy",
    )
    st.caption(f"Guardrails: `{guardrails_mode}`")
    st.caption(f"DB: `{settings.database_path.name}`")
    if st.button("Reload Config / Clear Cache", use_container_width=True):
        get_settings.cache_clear()
        st.cache_resource.clear()
        st.rerun()

if section == "Dashboard":
    render_dashboard(db)
elif section == "Invoice Processing":
    render_invoice_processing(db, pipeline, auto_send_email=auto_send_email)
elif section == "Work Order Management":
    render_work_order_management(db)
elif section == "Invoice vs Work Order Comparison":
    render_comparison(db)
elif section == "Classification Results":
    render_classification_results(db)
elif section == "Excel Reports":
    render_excel_reports(db)
elif section == "Email Automation":
    render_email_automation(db, auto_send_enabled=auto_send_email)
elif section == "Audit Logs":
    render_audit_logs(db)
