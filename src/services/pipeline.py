"""End-to-end invoice verification pipeline with guardrails, in-place re-verification, SAP & email."""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from config.settings import PolicyConfig, Settings, get_policy, get_settings
from src.db.database import DatabaseManager
from src.db.repositories import (
    AuditRepository,
    BatchRepository,
    EmailLogRepository,
    InvoiceRepository,
    MasterDataRepository,
    SapRepository,
    WorkOrderRepository,
)
from src.services.batch_processor import (
    ExtractedUploadItem,
    ExtractorAdapter,
    ExtractorFn,
    safe_unpack_uploads,
)
from src.services.classification import ClassificationEngine
from src.services.comparison import InvoiceComparisonEngine, redact_sensitive_text
from src.services.email_service import EmailService
from src.services.excel_reporter import generate_excel_report
from src.services.guardrails import GuardrailReport, SecurityGuardrailsEngine
from src.services.semantic_verifier import SemanticVerifier

logger = logging.getLogger(__name__)


class VerificationPipeline:
    """Orchestrates single and batch invoice processing end-to-end."""

    def __init__(
        self,
        db: DatabaseManager,
        settings: Settings | None = None,
        policy: PolicyConfig | None = None,
        extractor_fn: ExtractorFn | None = None,
    ):
        self.db = db
        self.settings = settings or get_settings()
        self.policy = policy or get_policy()
        self.wo_repo = WorkOrderRepository(db)
        self.master_repo = MasterDataRepository(db)
        self.batch_repo = BatchRepository(db)
        self.invoice_repo = InvoiceRepository(db)
        self.sap_repo = SapRepository(db)
        self.email_repo = EmailLogRepository(db)
        self.audit_repo = AuditRepository(db)

        self.guardrails = SecurityGuardrailsEngine(self.settings.guardrails_config_dir)
        self.comparison_engine = InvoiceComparisonEngine(self.settings, self.policy)
        self.semantic_verifier = SemanticVerifier(self.settings, self.policy)
        self.classifier = ClassificationEngine(self.settings, self.policy)
        self.email_service = EmailService(
            self.email_repo,
            self.invoice_repo,
            self.master_repo,
            self.audit_repo,
            self.settings,
            self.policy,
        )
        self._adapter = ExtractorAdapter(self.settings)
        self.extractor_fn = extractor_fn or (
            lambda fname, raw: self._adapter.extract_pdf_bytes(fname, raw, verbose=True)
        )

    def _resolve_case_id(self, file_hash: str, inv_num: str | None) -> tuple[str, str | None, bool]:
        """
        Return deterministic (case_id, original_created_at, is_reprocess_same_pdf).
        Guarantees 1 PDF (file_hash) maps to 1 record without random CASE- UUIDs.
        """
        existing = self.invoice_repo.get_by_file_hash(file_hash)
        if existing:
            return existing["case_id"], existing.get("created_at"), True

        base = inv_num.strip() if inv_num and inv_num.strip() else f"DOC-{file_hash[:8].upper()}"
        if self.invoice_repo.get_by_case_id(base):
            # A different PDF already claims this invoice number -> separate duplicate record
            return f"{base}-DUP-{file_hash[:6].upper()}", None, False
        return base, None, False

    def process_extracted_json(
        self,
        extraction: dict[str, Any],
        filename: str,
        file_hash: str,
        batch_id: str | None = None,
        actor: str = "pipeline",
        auto_send_email: bool | None = None,
    ) -> dict[str, Any]:
        """Run guardrails, deterministic checks, semantic AI check, classification, SAP mock & email."""
        fields = extraction.get("fields") or {}

        def _first_field(*names: str) -> str | None:
            for name in names:
                entry = fields.get(name)
                if isinstance(entry, dict) and entry.get("value"):
                    return str(entry["value"]).strip()
            return None

        inv_num = _first_field("invoice_number", "inv_number", "invoice_no")
        inv_date = _first_field("invoice_date", "issue_date", "date")
        supplier_name = _first_field("supplier_name", "vendor_name", "seller_name")
        wo_ref = _first_field(
            "work_order_reference",
            "work_order_number",
            "work_order",
            "wo_number",
            "wo_reference",
            "wo_id",
        )

        case_id, orig_created_at, is_reprocess = self._resolve_case_id(file_hash, inv_num)

        # Security / NeMo Guardrails scan
        if self.settings.guardrails_enabled:
            guardrail_report = self.guardrails.scan_extraction(extraction)
        else:
            guardrail_report = GuardrailReport(engine_mode="disabled", passed=True, injection_detected=False)

        work_order = self.wo_repo.get_by_number(wo_ref)
        supplier = None
        if work_order:
            supplier = self.master_repo.get_supplier(
                supplier_id=work_order.get("supplier_id"),
                vendor_name=work_order.get("vendor_name"),
            )
        elif supplier_name:
            supplier = self.master_repo.get_supplier(vendor_name=supplier_name)

        contract = (
            self.master_repo.get_contract(work_order.get("contract_reference"))
            if work_order
            else None
        )
        gl_mapping = (
            self.master_repo.get_gl_mapping(work_order.get("service_category"))
            if work_order
            else None
        )

        duplicates = self.invoice_repo.find_duplicates(
            file_hash=file_hash,
            invoice_number=inv_num,
            supplier_name=supplier_name,
            wo_number=work_order["wo_number"] if work_order else wo_ref,
            exclude_case_id=case_id,
        )
        cum_before = (
            self.invoice_repo.get_cumulative_billed_for_wo(work_order["wo_number"], exclude_case_id=case_id)
            if work_order
            else Decimal("0.00")
        )

        comparison = self.comparison_engine.compare(
            extraction=extraction,
            work_order=work_order,
            supplier=supplier,
            contract=contract,
            duplicates=duplicates,
            cumulative_billed_before=cum_before,
        )
        comp_dict = comparison.to_dict()
        comp_dict["guardrails"] = guardrail_report.to_dict()

        semantic = self.semantic_verifier.verify(extraction, work_order, comp_dict)
        decision = self.classifier.classify(
            case_id=case_id,
            filename=filename,
            extraction=extraction,
            comparison=comparison,
            semantic=semantic,
            work_order=work_order,
            supplier=supplier,
            gl_mapping=gl_mapping,
            guardrail_report=guardrail_report,
        )

        clean_rationale, _, _ = self.guardrails.redact_pii(redact_sensitive_text(decision.rationale))
        ext_conf = extraction.get("extraction_confidence") or {}

        record = self.invoice_repo.save_record(
            {
                "case_id": case_id,
                "batch_id": batch_id,
                "filename": filename,
                "file_hash": file_hash,
                "invoice_number": inv_num,
                "invoice_date": inv_date,
                "supplier_name": supplier_name,
                "wo_number": comparison.wo_number,
                "wo_version_used": comparison.wo_version_used,
                "currency": comparison.currency,
                "invoice_amount": comparison.invoice_amount,
                "approved_amount": comparison.approved_amount,
                "payment_amount_requested": decision.payment_request.get("payment_amount_requested"),
                "extraction_confidence": float(ext_conf.get("score") or 0.0),
                "extraction_needs_review": bool(ext_conf.get("needs_review", True)),
                "workflow_state": decision.workflow_state,
                "classification": decision.classification,
                "classification_rationale": clean_rationale,
                "processing_status": "SUCCESS",
                "error_message": None,
                "extraction_json": extraction,
                "comparison_json": comp_dict,
                "semantic_json": semantic,
                "payment_request_json": decision.payment_request,
                "created_at": orig_created_at,
            }
        )

        # Auto-submit mock SAP payload ONLY when guardrails & all deterministic criteria pass
        sap_ok, _ = self.guardrails.validate_sap_generation(decision.workflow_state, guardrail_report)
        if sap_ok:
            sap_rec = self.sap_repo.submit_request(case_id, decision.payment_request)
            self.audit_repo.log(
                entity_type="SAP_PAYMENT",
                entity_id=sap_rec["sap_request_id"],
                action="AUTO_SUBMITTED_MOCK_SAP",
                actor=actor,
                case_id=case_id,
                details={"amount": comparison.invoice_amount, "wo_number": comparison.wo_number},
            )

        # Generate email preview (and auto-send if EMAIL_AUTO_SEND_ENABLED=true)
        self.email_service.create_preview_log(
            record, work_order=work_order, auto_send_override=auto_send_email
        )

        if not guardrail_report.passed:
            self.audit_repo.log(
                entity_type="INVOICE_CASE",
                entity_id=case_id,
                action="GUARDRAIL_BLOCKED",
                actor=actor,
                case_id=case_id,
                details=guardrail_report.to_dict(),
            )

        self.audit_repo.log(
            entity_type="INVOICE_CASE",
            entity_id=case_id,
            action="REPROCESSED_IN_PLACE" if is_reprocess else "PROCESSED",
            actor=actor,
            case_id=case_id,
            details={
                "filename": filename,
                "wo_number": comparison.wo_number,
                "wo_version_used": comparison.wo_version_used,
                "workflow_state": decision.workflow_state,
                "classification": decision.classification,
                "guardrail_mode": guardrail_report.engine_mode,
                "hard_failures": comparison.hard_failures,
                "warnings": comparison.warnings,
            },
        )
        return self.invoice_repo.get_by_case_id(case_id)  # type: ignore[return-value]

    def reverify_cases_for_wo(self, wo_number: str, actor: str = "wo_upload_reverify") -> list[dict[str, Any]]:
        """Re-verify existing invoice records matching a newly uploaded or amended Work Order."""
        candidates = self.invoice_repo.find_cases_by_wo(wo_number)
        updated: list[dict[str, Any]] = []
        for rec in candidates:
            ext = rec.get("extraction_json")
            if not isinstance(ext, dict):
                continue
            refreshed = self.process_extracted_json(
                extraction=ext,
                filename=rec["filename"],
                file_hash=rec["file_hash"],
                batch_id=rec.get("batch_id"),
                actor=actor,
            )
            updated.append(refreshed)
        return updated

    def _record_failed_item(
        self,
        item: ExtractedUploadItem,
        error_msg: str,
        batch_id: str | None,
        actor: str,
    ) -> dict[str, Any]:
        existing = self.invoice_repo.get_by_file_hash(item.file_hash)
        case_id = existing["case_id"] if existing else f"DOC-{item.file_hash[:8].upper()}"
        orig_created_at = existing.get("created_at") if existing else None
        rationale = f"Extraction or file validation failed: {error_msg}. Do not approve or pay."
        pay_req = {
            "sap_payment_generated": False,
            "classification": "Missing Information",
            "validation_status": "NEEDS_REVIEW",
            "case_id": case_id,
            "invoice_number": None,
            "work_order_number": None,
            "payment_amount_requested": None,
            "flags": ["EXTRACTION_FAILED"],
            "reason": rationale,
        }
        record = self.invoice_repo.save_record(
            {
                "case_id": case_id,
                "batch_id": batch_id,
                "filename": item.filename,
                "file_hash": item.file_hash,
                "extraction_confidence": 0.0,
                "extraction_needs_review": True,
                "workflow_state": "NEEDS_REVIEW",
                "classification": "Missing Information",
                "classification_rationale": rationale,
                "processing_status": "FAILED",
                "error_message": error_msg,
                "payment_request_json": pay_req,
                "created_at": orig_created_at,
            }
        )
        self.audit_repo.log(
            entity_type="INVOICE_CASE",
            entity_id=case_id,
            action="EXTRACTION_FAILED",
            actor=actor,
            case_id=case_id,
            details={"filename": item.filename, "error": error_msg},
        )
        return record

    def process_batch(
        self,
        files: list[tuple[str, bytes]],
        actor: str = "batch_user",
        generate_report: bool = True,
        auto_send_email: bool | None = None,
    ) -> dict[str, Any]:
        """Process multiple PDFs and/or ZIP archives with per-file error isolation."""
        unpacked = safe_unpack_uploads(files)
        batch_id = self.batch_repo.create(total_files=len(unpacked))
        results: list[dict[str, Any]] = []
        processed = 0
        failed = 0

        for item in unpacked:
            if item.error or not item.pdf_bytes:
                failed += 1
                results.append(
                    self._record_failed_item(item, item.error or "Empty file", batch_id, actor)
                )
                continue

            try:
                extraction = self.extractor_fn(item.filename, item.pdf_bytes)
                rec = self.process_extracted_json(
                    extraction=extraction,
                    filename=item.filename,
                    file_hash=item.file_hash,
                    batch_id=batch_id,
                    actor=actor,
                    auto_send_email=auto_send_email,
                )
                processed += 1
                results.append(rec)
            except Exception as exc:  # noqa: BLE001
                logger.exception("Batch item '%s' failed: %s", item.filename, exc)
                failed += 1
                results.append(self._record_failed_item(item, str(exc), batch_id, actor))

        self.batch_repo.finish(batch_id, processed_count=processed, failed_count=failed)

        report_path = None
        if generate_report and results:
            wo_map = {w["wo_number"].upper(): w for w in self.wo_repo.list_all()}
            path_obj = generate_excel_report(
                results, work_orders_by_num=wo_map, filename=f"{batch_id}_report.xlsx"
            )
            report_path = str(path_obj)
            for rec in results:
                self.invoice_repo.update_report_path(rec["case_id"], report_path)

        return {
            "batch": self.batch_repo.get(batch_id),
            "records": results,
            "report_path": report_path,
        }
