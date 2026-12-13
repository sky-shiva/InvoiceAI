"""Comparison, Classification, Excel Reports, Email Automation, and Audit Log Streamlit sections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import PROJECT_ROOT, get_policy, get_settings
from src.db.database import DatabaseManager
from src.db.repositories import (
    AuditRepository,
    EmailLogRepository,
    InvoiceRepository,
    MasterDataRepository,
    SapRepository,
    WorkOrderRepository,
)
from src.services.email_service import TEMPLATES, EmailService
from src.services.excel_reporter import generate_excel_report
from src.ui.styles import render_banner, show_pdf_preview, state_badge


def _pick_case(records: list[dict[str, Any]], key: str) -> dict[str, Any] | None:
    if not records:
        st.info("No processed invoice cases yet. Process an invoice first.")
        return None
    options = [f"{r['case_id']} | {r.get('invoice_number') or 'N/A'} | {r['filename']}" for r in records]
    default_id = st.session_state.get("selected_case_id")
    default_idx = 0
    if default_id:
        for i, r in enumerate(records):
            if r["case_id"] == default_id:
                default_idx = i
                break
    selected_label = st.selectbox("Select Verification Case", options, index=default_idx, key=key)
    sel_case_id = selected_label.split(" | ")[0]
    st.session_state["selected_case_id"] = sel_case_id
    return next((r for r in records if r["case_id"] == sel_case_id), records[0])


def render_comparison(db: DatabaseManager) -> None:
    render_banner(
        "Invoice vs Work Order Comparison",
        "Inspect deterministic checks (Decimal-safe), semantic AI findings, extracted evidence, and PDF preview.",
    )
    records = InvoiceRepository(db).list_records(limit=200)
    rec = _pick_case(records, key="comp_case_pick")
    if not rec:
        return

    wo = WorkOrderRepository(db).get_by_number(rec.get("wo_number"))
    comp = rec.get("comparison_json") or {}
    sem = rec.get("semantic_json") or {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Extraction Confidence", f"{(rec.get('extraction_confidence') or 0):.0%}")
    m2.metric("Workflow State", rec["workflow_state"])
    m3.metric("Invoice Amount", f"{rec.get('currency') or ''} {rec.get('invoice_amount') or 'N/A'}")
    m4.metric("Approved WO Amount", f"{rec.get('currency') or ''} {rec.get('approved_amount') or 'N/A'}")

    st.markdown(f"**Official Classification:** `{rec['classification']}` &nbsp; {state_badge(rec['workflow_state'])}", unsafe_allow_html=True)
    st.write(f"**Rationale:** {rec['classification_rationale']}")

    col_det, col_wo = st.columns(2)
    with col_det:
        st.subheader("Deterministic Validation Checks")
        checks = comp.get("checks") or []
        if checks:
            st.dataframe(
                pd.DataFrame([{"Check": c["name"], "Status": c["status"], "Detail": c["message"]} for c in checks]),
                use_container_width=True,
                hide_index=True,
            )
        if comp.get("hard_failures"):
            for f in comp["hard_failures"]:
                st.error(f)
        if comp.get("warnings"):
            for w in comp["warnings"]:
                st.warning(w)

    with col_wo:
        st.subheader("Linked Work Order & Semantic AI Check")
        if wo:
            st.json(
                {
                    "wo_number": wo["wo_number"],
                    "version": wo["version"],
                    "status": wo["status"],
                    "assigned_vendor": wo["vendor_name"],
                    "customer_requested_by": wo.get("customer_name"),
                    "branch_name": wo.get("branch_name") or wo.get("site_location"),
                    "field_ticket_ref": wo.get("field_ticket_ref"),
                    "authorized_scope": wo.get("authorized_scope"),
                    "approved_amount": wo["approved_amount"],
                    "issue_date": wo["issue_date"],
                    "completion_deadline": wo["completion_deadline"],
                    "completion_date": wo.get("completion_date"),
                    "completion_notes": wo.get("completion_notes"),
                }
            )
            if comp.get("line_item_matches"):
                st.write("**Item-Level Service & Quantity Matching**")
                st.dataframe(pd.DataFrame(comp["line_item_matches"]), use_container_width=True, hide_index=True)
        else:
            st.error(
                f"Work order not found for invoice `{rec.get('invoice_number') or rec['filename']}`: "
                f"referenced Work Order `{rec.get('wo_number') or 'MISSING'}` was not found in the database."
            )

        if sem:
            st.write("**Semantic AI Alignment**")
            st.json(sem)

    left, right = st.columns(2)
    with left:
        with st.expander("Security & NeMo Guardrails Scan"):
            st.json(comp.get("guardrails") or {})
        with st.expander("Extracted Invoice JSON & Evidence"):
            st.json(rec.get("extraction_json") or {})
        with st.expander("SAP / Excel Payment Request (JSON)"):
            st.json(rec.get("payment_request_json") or {})
    with right:
        candidate_pdf = PROJECT_ROOT / rec["filename"]
        if candidate_pdf.is_file():
            with st.expander("Original PDF Preview", expanded=False):
                show_pdf_preview(candidate_pdf.read_bytes())


def render_classification_results(db: DatabaseManager) -> None:
    render_banner(
        "Classification Results & Human-in-the-Loop Controls",
        "Review official Excel Classification categories separately from workflow states, apply audited human overrides, and submit approved cases to Mock SAP.",
    )
    inv_repo = InvoiceRepository(db)
    sap_repo = SapRepository(db)
    audit_repo = AuditRepository(db)
    policy = get_policy()
    categories = policy.category_names()

    records = inv_repo.list_records(limit=300)
    if not records:
        st.info("No classification results yet.")
        return

    df = pd.DataFrame(
        [
            {
                "Case ID": r["case_id"],
                "WO#": r.get("wo_number") or "MISSING",
                "Invoice #": r.get("invoice_number") or "N/A",
                "Vendor": r.get("supplier_name") or "N/A",
                "Amount": r.get("invoice_amount") or "N/A",
                "Classification": r["classification"],
                "Workflow State": r["workflow_state"],
                "Override By": r.get("human_override_by") or "-",
            }
            for r in records
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Quick Excel download right on Classification Results too
    wo_map = {w["wo_number"].upper(): w for w in WorkOrderRepository(db).list_all()}
    quick_xlsx = generate_excel_report(records, work_orders_by_num=wo_map, filename="latest_classification_report.xlsx")
    st.download_button(
        label="⬇️ Download Classification & Payment Excel (.xlsx)",
        data=quick_xlsx.read_bytes(),
        file_name=quick_xlsx.name,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        type="primary",
    )

    rec = _pick_case(records, key="cls_case_pick")
    if not rec:
        return

    if st.button(f"Delete Selected Record ({rec['case_id']})", type="secondary"):
        inv_repo.delete_case(rec["case_id"])
        audit_repo.log("INVOICE_CASE", rec["case_id"], "DELETED_UI", actor="ui_user")
        st.session_state.pop("selected_case_id", None)
        st.success(f"Deleted `{rec['case_id']}`.")
        st.rerun()

    col_ov, col_sap = st.columns(2)
    with col_ov:
        st.subheader("Human Review Override (Audited)")
        with st.form("override_form"):
            new_wf = st.selectbox(
                "Workflow State",
                ["AUTO_APPROVE", "NEEDS_REVIEW", "HOLD", "REJECT"],
                index=["AUTO_APPROVE", "NEEDS_REVIEW", "HOLD", "REJECT"].index(rec["workflow_state"])
                if rec["workflow_state"] in ["AUTO_APPROVE", "NEEDS_REVIEW", "HOLD", "REJECT"]
                else 1,
            )
            new_cls = st.selectbox(
                "Official Excel Classification",
                categories,
                index=categories.index(rec["classification"]) if rec["classification"] in categories else 0,
            )
            actor = st.text_input("Reviewer Name*", value="ap_senior_reviewer")
            reason = st.text_area("Mandatory Override Justification*", value="")
            if st.form_submit_button("Apply Override", type="primary"):
                if not reason.strip():
                    st.error("Override justification is mandatory.")
                else:
                    new_rat = f"[Human Override by {actor}: {reason}] {rec['classification_rationale']}"
                    inv_repo.update_override(rec["case_id"], new_wf, new_cls, new_rat, actor, reason)
                    audit_repo.log(
                        "INVOICE_CASE",
                        rec["case_id"],
                        "HUMAN_OVERRIDE",
                        actor=actor,
                        case_id=rec["case_id"],
                        details={"workflow_state": new_wf, "classification": new_cls, "reason": reason},
                    )
                    st.success("Override recorded and audited.")
                    st.rerun()

    with col_sap:
        st.subheader("Simulated SAP Payment Endpoint")
        if rec["workflow_state"] == "AUTO_APPROVE":
            if st.button("Submit Payment Request to Mock SAP", type="primary", use_container_width=True):
                sap_rec = sap_repo.submit_request(rec["case_id"], rec["payment_request_json"])
                audit_repo.log("SAP_PAYMENT", sap_rec["sap_request_id"], "MANUAL_SUBMIT_MOCK_SAP", actor="ui_user", case_id=rec["case_id"])
                st.success(f"Submitted to Mock SAP: `{sap_rec['sap_request_id']}`")
        else:
            st.warning(
                f"Mock SAP submission is blocked because workflow state is `{rec['workflow_state']}`. "
                "Only `AUTO_APPROVE` cases can be submitted."
            )

        sap_list = sap_repo.list_all(limit=10)
        if sap_list:
            st.write("Recent Mock SAP Submissions")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "SAP ID": s["sap_request_id"],
                            "Case ID": s["case_id"],
                            "WO#": s["wo_number"],
                            "Amount": f"{s['currency']} {s['amount']}",
                            "Status": s["status"],
                            "Submitted": s["submitted_at"],
                        }
                        for s in sap_list
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )


def render_excel_reports(db: DatabaseManager) -> None:
    render_banner(
        "Mandatory 6-Column Excel Reports (.xlsx)",
        "Exact schema: WO# | Description | Completion Notes | Classification | Classification rationale | Payment Request(JSON)",
    )
    inv_repo = InvoiceRepository(db)
    wo_repo = WorkOrderRepository(db)
    audit_repo = AuditRepository(db)
    settings = get_settings()

    records = inv_repo.list_records(limit=500)
    if not records:
        st.info("Process at least one invoice before generating an Excel report.")
        return

    c1, c2 = st.columns([3, 1])
    custom_filename = c1.text_input("Report Filename (.xlsx)", value="smartinvoice_verification_report.xlsx")
    if c2.button("Generate Excel Report", type="primary", use_container_width=True):
        wo_map = {w["wo_number"].upper(): w for w in wo_repo.list_all()}
        out_path = generate_excel_report(records, work_orders_by_num=wo_map, filename=custom_filename)
        for r in records:
            inv_repo.update_report_path(r["case_id"], str(out_path))
        audit_repo.log("EXCEL_REPORT", out_path.name, "GENERATED_UI", actor="ui_user", details={"rows": len(records)})
        st.success(f"Generated `{out_path}` with {len(records)} rows.")

    out_files = sorted(settings.output_dir.glob("*.xlsx"), key=lambda p: p.stat().st_mtime, reverse=True)
    if out_files:
        st.subheader("Generated Reports in outputs/")
        chosen_file = st.selectbox("Select Report to Download / Preview", out_files, format_func=lambda p: p.name)
        st.download_button(
            label=f"Download {chosen_file.name}",
            data=chosen_file.read_bytes(),
            file_name=chosen_file.name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )
        preview_df = pd.read_excel(chosen_file)
        st.dataframe(preview_df, use_container_width=True, hide_index=True)


def render_email_automation(db: DatabaseManager, auto_send_enabled: bool) -> None:
    render_banner(
        "Enterprise Email Automation Workspace",
        "Safe preview-first vendor & internal exception communications with Work Order recipient resolution.",
    )
    inv_repo = InvoiceRepository(db)
    wo_repo = WorkOrderRepository(db)
    master_repo = MasterDataRepository(db)
    email_repo = EmailLogRepository(db)
    audit_repo = AuditRepository(db)
    email_svc = EmailService(email_repo, inv_repo, master_repo, audit_repo)

    records = inv_repo.list_records(limit=200)
    rec = _pick_case(records, key="email_case_pick")
    if not rec:
        return

    wo = wo_repo.get_by_number(rec.get("wo_number"))
    default_tpl = email_svc.select_template_key(rec)
    tpl_keys = list(TEMPLATES.keys())

    c_top1, c_top2, c_top3, c_top4 = st.columns(4)
    c_top1.metric("Related WO#", rec.get("wo_number") or "MISSING")
    c_top2.metric("Related Invoice #", rec.get("invoice_number") or "N/A")
    c_top3.metric("Classification", rec["classification"])
    c_top4.metric("Email Status", rec.get("email_status") or "PREVIEW")

    selected_tpl = st.selectbox(
        "Email Scenario Template",
        tpl_keys,
        index=tpl_keys.index(default_tpl) if default_tpl in tpl_keys else 0,
        format_func=lambda k: TEMPLATES[k]["label"],
    )
    draft = email_svc.generate_draft(rec, work_order=wo, template_key=selected_tpl)

    with st.form("email_composer_form"):
        ec1, ec2 = st.columns(2)
        recipient = ec1.text_input("Recipient (Resolved from WO / Contact Directory)", value=draft["recipient"])
        cc = ec2.text_input("CC", value=draft["cc"] or "")
        subject = st.text_input("Subject", value=draft["subject"])
        body = st.text_area("Email Body", value=draft["body"], height=260)

        b1, b2 = st.columns(2)
        save_preview = b1.form_submit_button("Save Preview Draft", use_container_width=True)
        send_now = b2.form_submit_button("Send Email", type="primary", use_container_width=True)

        if save_preview:
            email_repo.create(
                {
                    "case_id": rec["case_id"],
                    "wo_number": rec.get("wo_number"),
                    "invoice_number": rec.get("invoice_number"),
                    "classification": rec["classification"],
                    "recipient": recipient,
                    "cc": cc,
                    "subject": subject,
                    "body": body,
                    "template_name": draft["template_name"],
                    "provider": get_settings().email_provider,
                    "status": "PREVIEW",
                }
            )
            inv_repo.update_email_status(rec["case_id"], "PREVIEW_SAVED")
            st.success("Email preview saved to log (not sent).")

        if send_now:
            if not auto_send_enabled and get_settings().email_provider.lower() == "smtp":
                st.warning(
                    "Administrator auto-send / live SMTP sending is disabled in sidebar settings. "
                    "Enable it or use mock_mailbox mode."
                )
            else:
                try:
                    sent = email_svc.send_email(
                        payload={
                            "case_id": rec["case_id"],
                            "wo_number": rec.get("wo_number"),
                            "invoice_number": rec.get("invoice_number"),
                            "classification": rec["classification"],
                            "recipient": recipient,
                            "cc": cc,
                            "subject": subject,
                            "body": body,
                            "template_name": draft["template_name"],
                        },
                        actor="ui_admin",
                    )
                    st.success(f"Email dispatched ({sent['status']}) via `{sent['provider']}` to `{recipient}`.")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Email send blocked/failed: {exc}")

    st.subheader("Email Log (Mock Mailbox & SMTP History)")
    logs = email_repo.list_logs(limit=100)
    if logs:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "ID": l["id"],
                        "Case ID": l.get("case_id"),
                        "WO#": l.get("wo_number"),
                        "Invoice #": l.get("invoice_number"),
                        "Recipient": l["recipient"],
                        "Subject": l["subject"],
                        "Status": l["status"],
                        "Provider": l["provider"],
                        "Sent At": l.get("sent_at") or "-",
                    }
                    for l in logs
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )


def render_audit_logs(db: DatabaseManager) -> None:
    render_banner(
        "Enterprise Audit Trail",
        "Immutable event log covering extractions, Work Order versions, validations, classifications, overrides, SAP submissions, and emails.",
    )
    audit_repo = AuditRepository(db)
    col1, col2 = st.columns(2)
    ent_filter = col1.selectbox("Entity Type", ["ALL", "INVOICE_CASE", "WORK_ORDER", "SAP_PAYMENT", "EMAIL", "EXCEL_REPORT"])
    case_filter = col2.text_input("Filter by Case ID (optional)", placeholder="CASE-...")
    logs = audit_repo.list_logs(case_id=case_filter or None, entity_type=ent_filter, limit=300)
    if not logs:
        st.info("No audit entries recorded yet.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "ID": l["id"],
                    "Timestamp": l["created_at"],
                    "Entity": l["entity_type"],
                    "Entity ID": l["entity_id"],
                    "Action": l["action"],
                    "Actor": l["actor"],
                    "Case ID": l.get("case_id") or "-",
                    "Details": json.dumps(l["details"], ensure_ascii=False),
                }
                for l in logs
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
