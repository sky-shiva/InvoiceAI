"""Enterprise email template generation, safe recipient resolution, and SMTP/mock delivery."""

from __future__ import annotations

import logging
import smtplib
from email.message import EmailMessage
from typing import Any

from config.settings import PolicyConfig, Settings, get_policy, get_settings
from src.db.repositories import AuditRepository, EmailLogRepository, InvoiceRepository, MasterDataRepository
from src.services.guardrails import SecurityGuardrailsEngine

logger = logging.getLogger(__name__)


TEMPLATES: dict[str, dict[str, str]] = {
    "missing_invalid_wo": {
        "label": "1. Missing or Invalid Work Order",
        "subject": "[Action Required] Missing or Invalid Work Order - Invoice {invoice_number} ({case_id})",
        "body": (
            "Dear {recipient_name},\n\n"
            "Automated invoice verification for case {case_id} could not proceed because the referenced "
            "Work Order ({wo_number}) is missing, invalid, cancelled, or expired.\n\n"
            "Invoice Details:\n"
            "- Invoice Number: {invoice_number}\n"
            "- Vendor on Invoice: {supplier_name}\n"
            "- Invoice Amount: {currency} {invoice_amount}\n"
            "- Classification: {classification}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Please verify the authorized Corrigo Work Order number or provide an amended Work Order approval "
            "before payment processing can continue.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "amount_discrepancy": {
        "label": "2. Invoice Amount Discrepancy",
        "subject": "[Hold] Financial Discrepancy Detected - WO {wo_number} / Invoice {invoice_number}",
        "body": (
            "Dear {recipient_name},\n\n"
            "Invoice {invoice_number} (Case {case_id}) has been placed on HOLD due to a financial discrepancy "
            "against Work Order {wo_number}.\n\n"
            "Financial Summary:\n"
            "- Approved Work Order Amount: {currency} {approved_amount}\n"
            "- Billed Invoice Amount: {currency} {invoice_amount}\n"
            "- Classification: {classification}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Please submit a corrected invoice, credit memo, or an approved Work Order amendment matching "
            "the billed charges.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "vendor_mismatch": {
        "label": "3. Vendor Mismatch",
        "subject": "[Security / Control Hold] Vendor Mismatch - WO {wo_number} / Invoice {invoice_number}",
        "body": (
            "Dear {recipient_name},\n\n"
            "Invoice {invoice_number} (Case {case_id}) failed vendor verification against Work Order {wo_number}.\n\n"
            "Comparison Summary:\n"
            "- Authorized Work Order Vendor: {wo_vendor}\n"
            "- Supplier Extracted from Invoice: {supplier_name}\n"
            "- Classification: {classification}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Confirm supplier identity and vendor master mapping prior to releasing this invoice for approval.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "missing_completion": {
        "label": "4. Missing Completion Confirmation",
        "subject": "[Hold] Service Completion Confirmation Required - WO {wo_number}",
        "body": (
            "Dear {recipient_name},\n\n"
            "Invoice {invoice_number} (Case {case_id}) for Work Order {wo_number} cannot be released for payment "
            "because service completion has not been confirmed in the Work Order record.\n\n"
            "Summary:\n"
            "- Work Order Status: {wo_status}\n"
            "- Invoice Amount: {currency} {invoice_amount}\n"
            "- Classification: {classification}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Please update the Work Order completion date and signed completion notes once the authorized "
            "work is verified on site.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "additional_docs_required": {
        "label": "5. Additional Documentation Required",
        "subject": "[Review Required] Additional Documentation Needed - Invoice {invoice_number} ({case_id})",
        "body": (
            "Dear {recipient_name},\n\n"
            "Case {case_id} (Invoice {invoice_number}, Work Order {wo_number}) requires additional supporting "
            "documentation or a legible copy due to incomplete or low-confidence extraction.\n\n"
            "Summary:\n"
            "- Classification: {classification}\n"
            "- Invoice Amount: {currency} {invoice_amount}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Please provide a clear PDF invoice with complete line-item breakdown and supporting sign-off.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "verification_completed": {
        "label": "6. Invoice Verification Completed",
        "subject": "[Approved] Invoice Verification Completed - WO {wo_number} / Invoice {invoice_number}",
        "body": (
            "Dear {recipient_name},\n\n"
            "Verification for Invoice {invoice_number} (Case {case_id}) against Work Order {wo_number} "
            "is complete and has passed all automated checks.\n\n"
            "Payment Summary:\n"
            "- Vendor: {wo_vendor}\n"
            "- Approved Amount: {currency} {approved_amount}\n"
            "- Payment Requested: {currency} {invoice_amount}\n"
            "- Classification: {classification}\n\n"
            "The SAP-ready payment request payload has been prepared for settlement.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
    "payment_review_required": {
        "label": "7. Payment Request Requires Review",
        "subject": "[Review Queue] Payment Request Requires Manual Review - WO {wo_number} / {invoice_number}",
        "body": (
            "Dear {recipient_name},\n\n"
            "Invoice {invoice_number} (Case {case_id}) linked to Work Order {wo_number} has been routed "
            "to the human review queue prior to SAP payment submission.\n\n"
            "Summary:\n"
            "- Vendor: {supplier_name}\n"
            "- Invoice Amount: {currency} {invoice_amount}\n"
            "- Approved WO Amount: {currency} {approved_amount}\n"
            "- Classification: {classification}\n\n"
            "Findings:\n{rationale}\n\n"
            "Required Action:\n"
            "Please review the side-by-side comparison and record an approval or rejection decision.\n\n"
            "Regards,\nEnterprise Accounts Payable Automation"
        ),
    },
}


class EmailService:
    """Drafts, safely routes, previews, and optionally sends enterprise notifications."""

    def __init__(
        self,
        email_repo: EmailLogRepository,
        invoice_repo: InvoiceRepository,
        master_repo: MasterDataRepository,
        audit_repo: AuditRepository,
        settings: Settings | None = None,
        policy: PolicyConfig | None = None,
    ):
        self.email_repo = email_repo
        self.invoice_repo = invoice_repo
        self.master_repo = master_repo
        self.audit_repo = audit_repo
        self.settings = settings or get_settings()
        self.policy = policy or get_policy()
        self.guardrails = SecurityGuardrailsEngine(self.settings.guardrails_config_dir)

    def select_template_key(self, record: dict[str, Any]) -> str:
        classification = record.get("classification", "")
        workflow_state = record.get("workflow_state", "")

        if workflow_state == "AUTO_APPROVE" and classification == "Straight-Through Payable":
            return "verification_completed"
        if classification == "Work Order Mismatch":
            return "missing_invalid_wo"
        if classification in {"Financial / Overbilling Discrepancy", "Tax Mismatch", "Contract / Rate Mismatch"}:
            return "amount_discrepancy"
        if classification == "Vendor Mismatch":
            return "vendor_mismatch"
        if classification == "Pending Completion":
            return "missing_completion"
        if classification in {"Missing Information", "Low Extraction Confidence"}:
            return "additional_docs_required"
        return "payment_review_required"

    def resolve_recipient(
        self,
        record: dict[str, Any],
        work_order: dict[str, Any] | None,
        template_key: str,
    ) -> tuple[str, str]:
        """
        Resolve recipient from trusted Work Order vendor record or internal Contact Directory.
        NEVER blindly sends to an arbitrary email extracted from an untrusted invoice PDF.
        """
        roles = self.policy.email_policy.get("escalation_roles", {})
        role_map = {
            "missing_invalid_wo": roles.get("missing_work_order", "Facilities Coordinator"),
            "vendor_mismatch": roles.get("vendor_mismatch", "Vendor Management Specialist"),
            "amount_discrepancy": roles.get("financial_discrepancy", "Accounts Payable Reviewer"),
            "missing_completion": roles.get("pending_completion", "Site Facilities Manager"),
            "additional_docs_required": roles.get("low_confidence", "Accounts Payable Reviewer"),
            "payment_review_required": roles.get("financial_discrepancy", "Accounts Payable Reviewer"),
            "verification_completed": roles.get("approved", "Accounts Payable Specialist"),
        }

        # 1. Trusted Work Order vendor email (for verified vendor exceptions/confirmations)
        if (
            template_key in {"verification_completed", "amount_discrepancy", "missing_completion"}
            and work_order
            and work_order.get("vendor_email")
        ):
            ok, _ = self.guardrails.validate_email_recipient(str(work_order["vendor_email"]))
            if ok:
                return str(work_order["vendor_email"]), str(work_order.get("vendor_name") or "Vendor Billing Team")

        # 2. Guardrailed extracted invoice email fallback ONLY for non-approval exception notices
        # when no Work Order vendor_email is available
        if (
            template_key != "verification_completed"
            and self.policy.email_policy.get("allow_extracted_email_fallback", True)
        ):
            fields = (record.get("extraction_json") or {}).get("fields") or {}
            for key in ("supplier_email", "vendor_email", "email"):
                entry = fields.get(key)
                if isinstance(entry, dict) and entry.get("value"):
                    cand = str(entry["value"]).strip()
                    ok, _ = self.guardrails.validate_email_recipient(cand)
                    if ok:
                        return cand, str(record.get("supplier_name") or "Vendor Contact")

        target_role = role_map.get(template_key, "Accounts Payable Reviewer")
        contact = self.master_repo.get_contact_by_role(target_role)
        if contact:
            return str(contact["email"]), f"{contact['name']} ({contact['role']})"

        return self.settings.email_default_cc, "Accounts Payable Review Team"

    def generate_draft(
        self,
        record: dict[str, Any],
        work_order: dict[str, Any] | None = None,
        template_key: str | None = None,
    ) -> dict[str, Any]:
        tkey = template_key or self.select_template_key(record)
        if tkey not in TEMPLATES:
            tkey = "payment_review_required"

        # Safety guard: never generate an approval confirmation if validation did not pass
        if tkey == "verification_completed" and record.get("workflow_state") != "AUTO_APPROVE":
            tkey = "payment_review_required"

        tpl = TEMPLATES[tkey]
        recipient_email, recipient_name = self.resolve_recipient(record, work_order, tkey)

        ctx = {
            "recipient_name": recipient_name,
            "case_id": record.get("case_id") or "N/A",
            "wo_number": record.get("wo_number") or "MISSING",
            "invoice_number": record.get("invoice_number") or "MISSING",
            "supplier_name": record.get("supplier_name") or "Unknown",
            "wo_vendor": (work_order or {}).get("vendor_name") or "Unknown",
            "wo_status": (work_order or {}).get("status") or "NOT_FOUND",
            "currency": record.get("currency") or "USD",
            "invoice_amount": record.get("invoice_amount") or "null",
            "approved_amount": record.get("approved_amount") or "null",
            "classification": record.get("classification") or "Pending Review",
            "rationale": record.get("classification_rationale") or "",
        }

        return {
            "case_id": record.get("case_id"),
            "wo_number": record.get("wo_number"),
            "invoice_number": record.get("invoice_number"),
            "classification": record.get("classification"),
            "template_name": tkey,
            "recipient": recipient_email,
            "cc": self.settings.email_default_cc,
            "subject": tpl["subject"].format(**ctx),
            "body": tpl["body"].format(**ctx),
            "status": "PREVIEW",
        }

    def create_preview_log(
        self,
        record: dict[str, Any],
        work_order: dict[str, Any] | None = None,
        template_key: str | None = None,
        auto_send_override: bool | None = None,
    ) -> dict[str, Any]:
        draft = self.generate_draft(record, work_order, template_key)
        draft["provider"] = self.settings.email_provider
        log_row = self.email_repo.create(draft)
        self.invoice_repo.update_email_status(record["case_id"], "PREVIEW_READY")

        should_auto_send = (
            auto_send_override
            if auto_send_override is not None
            else (self.settings.email_auto_send_enabled and bool(self.policy.email_policy.get("auto_send_enabled", False)))
        )
        if should_auto_send:
            return self.send_email(log_row["id"], actor="auto_email_policy")
        return log_row

    def send_email(
        self,
        email_id: int | None = None,
        payload: dict[str, Any] | None = None,
        actor: str = "admin",
    ) -> dict[str, Any]:
        if email_id is not None:
            logs = [l for l in self.email_repo.list_logs(limit=500) if l["id"] == email_id]
            if not logs:
                raise ValueError(f"Email draft ID {email_id} not found.")
            email_entry = logs[0]
        elif payload is not None:
            email_entry = self.email_repo.create({**payload, "provider": self.settings.email_provider, "status": "PENDING"})
            email_id = email_entry["id"]
        else:
            raise ValueError("Either email_id or payload must be provided.")

        # Safety & NeMo Guardrails check: block payment approval emails if invoice failed validation,
        # and verify email recipient & body contain no injection or disallowed domain.
        wf_state = "UNKNOWN"
        if email_entry.get("case_id"):
            rec = self.invoice_repo.get_by_case_id(email_entry["case_id"])
            if rec:
                wf_state = rec.get("workflow_state", "UNKNOWN")

        rec_ok, rec_msg = self.guardrails.validate_email_recipient(email_entry.get("recipient"))
        if not rec_ok:
            raise PermissionError(f"Email recipient blocked by guardrail: {rec_msg}")

        content_ok, content_msg = self.guardrails.validate_email_content(
            subject=email_entry["subject"],
            body=email_entry["body"],
            template_name=email_entry.get("template_name", ""),
            workflow_state=wf_state,
        )
        if not content_ok:
            raise PermissionError(content_msg)

        provider = self.settings.email_provider.lower()
        if provider == "smtp":
            msg = EmailMessage()
            msg["From"] = self.settings.email_from
            msg["To"] = email_entry["recipient"]
            if email_entry.get("cc"):
                msg["Cc"] = email_entry["cc"]
            msg["Subject"] = email_entry["subject"]
            msg.set_content(email_entry["body"])

            try:
                with smtplib.SMTP(self.settings.smtp_host, self.settings.smtp_port, timeout=20) as server:
                    if self.settings.smtp_use_tls:
                        server.starttls()
                    if self.settings.smtp_username and self.settings.smtp_password:
                        server.login(self.settings.smtp_username, self.settings.smtp_password)
                    server.send_message(msg)
                updated = self.email_repo.mark_sent(email_id, "SENT", "smtp")
            except Exception as exc:  # noqa: BLE001
                self.email_repo.mark_sent(email_id, "FAILED", "smtp", str(exc))
                raise RuntimeError(f"SMTP delivery failed: {exc}") from exc
        else:
            updated = self.email_repo.mark_sent(email_id, "SENT_MOCK", "mock_mailbox")

        if email_entry.get("case_id"):
            self.invoice_repo.update_email_status(email_entry["case_id"], updated["status"])  # type: ignore[index]

        self.audit_repo.log(
            entity_type="EMAIL",
            entity_id=str(email_id),
            action="EMAIL_SENT",
            actor=actor,
            case_id=email_entry.get("case_id"),
            details={
                "recipient": email_entry["recipient"],
                "subject": email_entry["subject"],
                "template": email_entry["template_name"],
                "status": updated["status"] if updated else "UNKNOWN",
            },
        )
        return updated  # type: ignore[return-value]
