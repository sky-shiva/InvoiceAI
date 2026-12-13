"""Dashboard, Invoice Processing, and Work Order Management Streamlit sections."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from config.settings import PROJECT_ROOT, get_settings
from src.db.database import DatabaseManager
from src.db.repositories import (
    BatchRepository,
    InvoiceRepository,
    MasterDataRepository,
    SapRepository,
    WorkOrderRepository,
    reset_all_data,
)
from src.services.batch_processor import compute_sha256
from src.services.pipeline import VerificationPipeline
from src.services.wo_extractor import WorkOrderIngestionService
from src.ui.styles import render_banner, show_pdf_preview, state_badge


def render_dashboard(db: DatabaseManager) -> None:
    render_banner(
        "Enterprise Invoice & Work Order Control Center",
        "Real-time straight-through automation, exception queues, SAP readiness, and policy controls.",
    )

    inv_repo = InvoiceRepository(db)
    wo_repo = WorkOrderRepository(db)
    sap_repo = SapRepository(db)
    batch_repo = BatchRepository(db)

    records = inv_repo.list_records(limit=500)
    wos = wo_repo.list_all()
    sap_reqs = sap_repo.list_all()
    batches = batch_repo.list_recent(limit=10)

    total = len(records)
    auto_count = sum(1 for r in records if r["workflow_state"] == "AUTO_APPROVE")
    review_count = sum(1 for r in records if r["workflow_state"] == "NEEDS_REVIEW")
    hold_count = sum(1 for r in records if r["workflow_state"] == "HOLD")
    reject_count = sum(1 for r in records if r["workflow_state"] == "REJECT")
    stp_rate = (auto_count / total * 100) if total else 0.0

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Processed Invoices", total)
    c2.metric("AUTO_APPROVE (SAP)", auto_count, f"{stp_rate:.1f}% STP")
    c3.metric("NEEDS_REVIEW", review_count)
    c4.metric("HOLD / Exceptions", hold_count)
    c5.metric("REJECT (Blocked)", reject_count)

    c6, c7, c8 = st.columns(3)
    c6.metric("Active / Total Work Orders", len(wos))
    c7.metric("Mock SAP Submissions", len(sap_reqs))
    c8.metric("Recent Batches", len(batches))

    if records:
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("Classification Breakdown")
            cls_series = pd.Series([r["classification"] for r in records]).value_counts()
            st.bar_chart(cls_series)
        with col_right:
            st.subheader("Workflow State Distribution")
            wf_series = pd.Series([r["workflow_state"] for r in records]).value_counts()
            st.bar_chart(wf_series)

        st.subheader("Recent Verification Cases")
        df = pd.DataFrame(
            [
                {
                    "Case ID": r["case_id"],
                    "File": r["filename"],
                    "Invoice #": r.get("invoice_number") or "N/A",
                    "WO #": r.get("wo_number") or "MISSING",
                    "Amount": f"{r.get('currency') or ''} {r.get('invoice_amount') or 'N/A'}".strip(),
                    "Workflow State": r["workflow_state"],
                    "Classification": r["classification"],
                    "Email Status": r.get("email_status"),
                    "Processed At": r.get("updated_at"),
                }
                for r in records[:25]
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info(
            "No invoices processed yet. First upload Work Order PDF(s) in **Work Order Management**, "
            "then upload Invoice PDF(s) in **Invoice Processing**."
        )

    with st.expander("Database & Output Cleanup (Reset Whole Data)"):
        st.warning(
            "This permanently clears all uploaded Work Orders, processed invoices, mock SAP payloads, "
            "email logs, audit logs, and generated Excel reports in `outputs/`."
        )
        confirm_reset = st.checkbox("Confirm permanent data reset", key="confirm_reset_all")
        if st.button("Clear / Reset All Data", type="secondary", disabled=not confirm_reset):
            counts = reset_all_data(db, output_dir=get_settings().output_dir)
            for k in (
                "last_batch_records",
                "last_report_path",
                "last_preview_pdf_bytes",
                "last_preview_pdf_name",
                "last_wo_ingest_results",
                "last_wo_preview_bytes",
                "last_wo_preview_name",
                "selected_case_id",
            ):
                st.session_state.pop(k, None)
            st.success(f"Cleared all data: {counts}")
            st.rerun()


def render_invoice_processing(
    db: DatabaseManager,
    pipeline: VerificationPipeline,
    auto_send_email: bool,
) -> None:
    render_banner(
        "Invoice Processing & Batch Ingestion",
        "Upload single PDFs, multiple PDFs, or ZIP archives (including nested folders) using the existing InvoiceExtractor.",
    )

    tab_upload, tab_sample, tab_json = st.tabs(
        ["PDF / ZIP Batch Upload", "Run Synthetic Sample Invoices", "Verify Pre-Extracted JSON"]
    )

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Upload Invoice PDF(s) or ZIP Archive(s)",
            type=["pdf", "zip"],
            accept_multiple_files=True,
            help="Supports multiple PDFs and nested ZIP folders. Each file is isolated if an error occurs.",
        )

        if uploaded_files:
            st.caption(f"{len(uploaded_files)} file(s) staged for verification.")
            first_pdf = next((f for f in uploaded_files if f.name.lower().endswith(".pdf")), None)
            if first_pdf is not None:
                st.session_state["last_preview_pdf_bytes"] = first_pdf.getvalue()
                st.session_state["last_preview_pdf_name"] = first_pdf.name

            if st.button("Extract, Match & Classify Batch", type="primary", use_container_width=True):
                raw_files = [(f.name, f.getvalue()) for f in uploaded_files]
                with st.spinner("Running PyMuPDF/OCR + Ollama extraction, guardrails, deterministic checks, and classification..."):
                    outcome = pipeline.process_batch(
                        raw_files,
                        actor="streamlit_user",
                        generate_report=True,
                        auto_send_email=auto_send_email,
                    )
                batch = outcome["batch"]
                records = outcome["records"]
                st.session_state["last_batch_records"] = records
                st.session_state["last_report_path"] = outcome.get("report_path")
                if records:
                    st.session_state["selected_case_id"] = records[0]["case_id"]

                st.success(
                    f"Batch `{batch['batch_id']}` finished: {batch['processed_count']} succeeded, "
                    f"{batch['failed_count']} failed."
                )

        if st.session_state.get("last_report_path"):
            rep_path = Path(st.session_state["last_report_path"])
            if rep_path.is_file():
                st.download_button(
                    label=f"⬇️ Download Excel Report ({rep_path.name})",
                    data=rep_path.read_bytes(),
                    file_name=rep_path.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    type="primary",
                    use_container_width=True,
                )

        if st.session_state.get("last_batch_records"):
            st.subheader("Latest Batch Results")
            for rec in st.session_state["last_batch_records"]:
                with st.expander(
                    f"{rec['case_id']} — {rec['filename']} | {rec['classification']} ({rec['workflow_state']})",
                    expanded=True,
                ):
                    st.markdown(state_badge(rec["workflow_state"]), unsafe_allow_html=True)
                    st.write(f"**Invoice #:** {rec.get('invoice_number') or 'N/A'} | **WO #:** {rec.get('wo_number') or 'MISSING'} | **Amount:** {rec.get('currency') or ''} {rec.get('invoice_amount') or 'N/A'}")
                    comp_flags = (rec.get("comparison_json") or {}).get("flags") or []
                    if "WO_NOT_FOUND" in comp_flags:
                        st.error(
                            f"Work order not found for invoice `{rec.get('invoice_number') or rec['filename']}`: "
                            f"`{rec.get('wo_number') or 'N/A'}` is not in the database."
                        )
                    st.write(f"**Rationale:** {rec['classification_rationale']}")
                    if rec.get("error_message"):
                        st.error(f"Extraction error: {rec['error_message']}")

        if st.session_state.get("last_preview_pdf_bytes"):
            with st.expander(f"PDF Preview: {st.session_state.get('last_preview_pdf_name', 'Invoice')}"):
                show_pdf_preview(st.session_state["last_preview_pdf_bytes"])

    with tab_sample:
        st.write(
            "Verify the repository's pre-extracted synthetic sample JSONs (`INV-2026-00074_with_email.json` "
            "and `INV-2026-00075_invoice.json`) against the seeded Work Orders without waiting on Ollama, "
            "or run full PDF extraction on the sample PDFs."
        )
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Verify Sample JSONs (Fast Offline Demo)", use_container_width=True):
                sample_jsons = [
                    PROJECT_ROOT / "INV-2026-00074_with_email.json",
                    PROJECT_ROOT / "INV-2026-00075_invoice.json",
                ]
                created = []
                for p in sample_jsons:
                    if p.is_file():
                        data = json.loads(p.read_text(encoding="utf-8"))
                        pdf_pair = p.with_suffix(".pdf")
                        fhash = compute_sha256(pdf_pair.read_bytes() if pdf_pair.is_file() else p.read_bytes())
                        # Make hash unique per demo run if already processed so user can see duplicate vs fresh
                        rec = pipeline.process_extracted_json(
                            extraction=data,
                            filename=pdf_pair.name if pdf_pair.is_file() else p.name,
                            file_hash=fhash,
                            actor="sample_demo",
                            auto_send_email=auto_send_email,
                        )
                        created.append(rec)
                if created:
                    st.session_state["selected_case_id"] = created[0]["case_id"]
                    st.success(f"Processed {len(created)} sample invoice(s). Check Comparison & Classification tabs!")
        with col2:
            if st.button("Run Full PDF Extractor on Sample PDFs (Requires Ollama)", use_container_width=True):
                pdfs = [
                    PROJECT_ROOT / "INV-2026-00074_with_email.pdf",
                    PROJECT_ROOT / "INV-2026-00075_invoice.pdf",
                ]
                raw = [(p.name, p.read_bytes()) for p in pdfs if p.is_file()]
                if raw:
                    with st.spinner("Running InvoiceExtractor on sample PDFs..."):
                        outcome = pipeline.process_batch(raw, actor="sample_pdf_demo")
                    st.success(f"Batch {outcome['batch']['batch_id']} complete.")

    with tab_json:
        json_text = st.text_area(
            "Paste Extractor JSON Output",
            height=220,
            placeholder='{"document_type": "invoice", "fields": {...}, "line_items": [...], "extraction_confidence": {...}}',
        )
        custom_name = st.text_input("Document Filename", value="manual_upload.pdf")
        if st.button("Verify Pasted JSON", use_container_width=True):
            try:
                parsed = json.loads(json_text)
                rec = pipeline.process_extracted_json(
                    extraction=parsed,
                    filename=custom_name,
                    file_hash=compute_sha256(json_text.encode("utf-8")),
                    actor="manual_json",
                    auto_send_email=auto_send_email,
                )
                st.session_state["selected_case_id"] = rec["case_id"]
                st.success(f"Case `{rec['case_id']}` classified as **{rec['classification']}** ({rec['workflow_state']}).")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Invalid JSON or verification error: {exc}")


def render_work_order_management(db: DatabaseManager) -> None:
    render_banner(
        "Work Order & Enterprise Master Data Management",
        "Upload Work Order PDFs to extract and store authorized Work Orders, search records, track amendments, and inspect master data.",
    )

    wo_repo = WorkOrderRepository(db)
    master_repo = MasterDataRepository(db)
    wo_ingestion = WorkOrderIngestionService(db)

    tab_upload, tab_view, tab_amend, tab_master = st.tabs(
        ["Upload Work Order PDF", "Search & View Work Orders", "Amend / Update Work Order", "UC05 Master Data"]
    )

    with tab_upload:
        st.write(
            "Upload one or more Work Order PDFs (or a `.zip` archive). The system extracts text/OCR via "
            "`extractor.py`, structures fields and line items via Ollama, and stores them in SQLite."
        )
        wo_files = st.file_uploader(
            "Upload Work Order PDF(s) or ZIP Archive",
            type=["pdf", "zip"],
            accept_multiple_files=True,
            key="wo_pdf_uploader",
        )
        update_existing = st.checkbox(
            "Create a new amendment version if WO# already exists",
            value=True,
        )

        if wo_files:
            first_wo_pdf = next((f for f in wo_files if f.name.lower().endswith(".pdf")), None)
            if first_wo_pdf is not None:
                st.session_state["last_wo_preview_bytes"] = first_wo_pdf.getvalue()
                st.session_state["last_wo_preview_name"] = first_wo_pdf.name

            if st.button("Extract & Save Work Order(s)", type="primary", use_container_width=True):
                raw_files = [(f.name, f.getvalue()) for f in wo_files]
                with st.spinner("Extracting Work Order PDF(s) via PyMuPDF/OCR + Ollama..."):
                    ingest_results = wo_ingestion.ingest_files(
                        raw_files,
                        update_if_exists=update_existing,
                        actor="ui_wo_upload",
                    )
                st.session_state["last_wo_ingest_results"] = ingest_results

        if st.session_state.get("last_wo_ingest_results"):
            for res in st.session_state["last_wo_ingest_results"]:
                if res["status"] == "FAILED":
                    st.error(f"**{res['filename']}** failed: {res['error']}")
                else:
                    wo = res["work_order"]
                    st.success(
                        f"**{res['filename']}** → `{wo['wo_number']}` ({res['status']}, v{wo['version']}) | "
                        f"Vendor: {wo['vendor_name']} | Approved: {wo['currency']} {wo['approved_amount']}"
                    )
                    if res.get("reverified_cases"):
                        st.info(
                            "Automatically re-verified existing invoice(s) against this Work Order: "
                            + ", ".join(res["reverified_cases"])
                        )
                    with st.expander(f"Extracted Work Order Details: {wo['wo_number']}"):
                        st.json(wo)

        if st.session_state.get("last_wo_preview_bytes"):
            with st.expander(f"Work Order PDF Preview: {st.session_state.get('last_wo_preview_name', 'Work Order')}"):
                show_pdf_preview(st.session_state["last_wo_preview_bytes"])

    with tab_view:
        col_s, col_st = st.columns([3, 1])
        search_q = col_s.text_input("Search by WO#, Vendor, or Description", placeholder="e.g. WO-800075")
        status_f = col_st.selectbox("Status", ["ALL", "APPROVED", "IN_PROGRESS", "ACTIVE", "COMPLETED", "EXPIRED", "CANCELLED", "CLOSED"])
        wos = wo_repo.list_all(search=search_q or None, status=status_f)

        if not wos:
            st.info("No Work Orders in the database yet. Upload a Work Order PDF in the **Upload Work Order PDF** tab.")
        else:
            df = pd.DataFrame(
                [
                    {
                        "WO#": w["wo_number"],
                        "Vendor": w["vendor_name"],
                        "Customer": w.get("customer_name") or "-",
                        "Branch": w.get("branch_name") or w.get("site_location") or "-",
                        "Status": w["status"],
                        "Currency": w["currency"],
                        "Approved Amt": w["approved_amount"],
                        "Issue Date": w["issue_date"],
                        "Deadline": w["completion_deadline"],
                        "Completion Date": w.get("completion_date") or "-",
                        "Version": f"v{w['version']}",
                    }
                    for w in wos
                ]
            )
            st.dataframe(df, use_container_width=True, hide_index=True)

            chosen_wo = st.selectbox("Inspect Work Order Details & Version History", [w["wo_number"] for w in wos])
            detail = wo_repo.get_by_number(chosen_wo)
            if detail:
                c1, c2 = st.columns(2)
                with c1:
                    st.write(f"**Description:** {detail['description']}")
                    st.write(f"**Assigned Vendor:** {detail['vendor_name']} (`{detail.get('vendor_email') or 'N/A'}`)")
                    st.write(f"**Customer (Requested By):** {detail.get('customer_name') or 'N/A'}")
                    st.write(f"**Branch / Site:** {detail.get('branch_name') or detail.get('site_location') or 'N/A'} | **Field Ticket:** {detail.get('field_ticket_ref') or 'N/A'}")
                    st.write(f"**Authorized Scope:** {detail.get('authorized_scope') or 'Derived from items'}")
                    st.write(f"**Contract:** {detail.get('contract_reference') or 'None'}")
                    st.write(f"**Completion Notes:** {detail.get('completion_notes') or 'None'}")
                with c2:
                    st.write("**Authorized Line Items**")
                    if detail.get("items"):
                        st.dataframe(pd.DataFrame(detail["items"]), use_container_width=True, hide_index=True)
                    else:
                        st.caption("No line items attached.")
                with st.expander(f"Amendment / Version History (Current: v{detail['version']})"):
                    versions = wo_repo.get_versions(chosen_wo)
                    for v in versions:
                        st.markdown(f"- **v{v['version']}** at `{v['changed_at']}` by `{v['changed_by']}` — {v['change_reason']}")

                if st.button(f"Delete Work Order {chosen_wo}", type="secondary"):
                    wo_repo.delete(chosen_wo)
                    st.success(f"Deleted `{chosen_wo}`.")
                    st.rerun()

    with tab_amend:
        all_wos = wo_repo.list_all()
        if not all_wos:
            st.info("No Work Orders uploaded yet.")
        else:
            target_wo_num = st.selectbox("Select Work Order to Amend", [w["wo_number"] for w in all_wos], key="amend_wo_sel")
            cur = wo_repo.get_by_number(target_wo_num)
            if cur:
                with st.form("amend_wo_form"):
                    a1, a2, a3 = st.columns(3)
                    wo_statuses = ["APPROVED", "IN_PROGRESS", "ACTIVE", "COMPLETED", "EXPIRED", "CANCELLED", "CLOSED"]
                    new_status = a1.selectbox(
                        "Status",
                        wo_statuses,
                        index=wo_statuses.index(cur["status"])
                        if cur["status"] in wo_statuses
                        else 0,
                    )
                    new_amt = a2.text_input("Approved Amount", value=cur["approved_amount"])
                    new_comp_date = a3.text_input("Completion Date", value=cur.get("completion_date") or "")
                    new_notes = st.text_area("Completion Notes", value=cur.get("completion_notes") or "")
                    reason = st.text_input("Amendment Reason*", value="Updated completion or budget amendment")
                    if st.form_submit_button("Save Amendment (Increment Version)", type="primary"):
                        updated = wo_repo.update(
                            target_wo_num,
                            updates={
                                "status": new_status,
                                "approved_amount": new_amt,
                                "completion_date": new_comp_date or None,
                                "completion_notes": new_notes,
                            },
                            actor="ui_admin",
                            reason=reason,
                        )
                        if updated:
                            st.success(f"Amended `{updated['wo_number']}` to v{updated['version']}.")

    with tab_master:
        st.subheader("Synthetic Suppliers")
        st.dataframe(pd.DataFrame(master_repo.list_suppliers()), use_container_width=True, hide_index=True)
        st.subheader("Synthetic Contracts")
        st.dataframe(pd.DataFrame([{k: v for k, v in c.items() if k != "rate_cards"} for c in master_repo.list_contracts()]), use_container_width=True, hide_index=True)
        st.subheader("Contact Directory (Exception Routing)")
        st.dataframe(pd.DataFrame(master_repo.list_contacts()), use_container_width=True, hide_index=True)
        st.subheader("Accounting Unit / GL / Cost Center Mapping")
        st.dataframe(pd.DataFrame(master_repo.list_gl_mappings()), use_container_width=True, hide_index=True)
