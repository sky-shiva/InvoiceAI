"""Configurable classification engine separating APPROVE/HOLD/REJECT from official Excel Categories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config.settings import PolicyConfig, Settings, get_policy, get_settings
from src.services.comparison import ComparisonReport
from src.services.guardrails import GuardrailReport


@dataclass
class ClassificationDecision:
    classification: str
    workflow_state: str  # AUTO_APPROVE | HOLD | NEEDS_REVIEW | REJECT
    rationale: str
    payment_request: dict[str, Any]


class ClassificationEngine:
    """
    Maps deterministic validation, guardrails, and semantic AI checks to official
    Excel Classification categories and workflow states (AUTO_APPROVE / HOLD / REJECT).
    """

    def __init__(
        self,
        settings: Settings | None = None,
        policy: PolicyConfig | None = None,
    ):
        self.settings = settings or get_settings()
        self.policy = policy or get_policy()

    def classify(
        self,
        case_id: str,
        filename: str,
        extraction: dict[str, Any] | None,
        comparison: ComparisonReport,
        semantic: dict[str, Any],
        work_order: dict[str, Any] | None,
        supplier: dict[str, Any] | None,
        gl_mapping: dict[str, Any] | None,
        guardrail_report: GuardrailReport | None = None,
    ) -> ClassificationDecision:
        flags = set(comparison.flags)
        failures = list(comparison.hard_failures)
        warnings = list(comparison.warnings)

        guardrail_failed = guardrail_report is not None and not guardrail_report.passed
        if guardrail_failed and guardrail_report is not None:
            flags.add("PROMPT_INJECTION_DETECTED")
            failures.extend(guardrail_report.blocked_reasons)

        # ------------------------------------------------------------------
        # 1. REJECT: Confirmed hard policy failures
        # ------------------------------------------------------------------
        if guardrail_failed:
            classification = "Low Extraction Confidence"
            workflow_state = "HOLD"
        elif comparison.duplicate_status in {"HASH_DUPLICATE", "INVOICE_DUPLICATE"}:
            classification = "Duplicate Invoice"
            workflow_state = "REJECT"
        elif any(f in flags for f in ("WO_CANCELLED", "WO_REJECTED", "WO_EXPIRED", "WO_INVALID_STATUS")):
            classification = "Work Order Mismatch"
            workflow_state = "REJECT"
        elif comparison.vendor_match_status == "MISMATCH" or "SUPPLIER_INACTIVE" in flags:
            classification = "Vendor Mismatch"
            workflow_state = "REJECT"
        elif comparison.customer_match_status == "MISMATCH":
            classification = "Work Order Mismatch"
            workflow_state = "REJECT"
        elif "UNAUTHORIZED_SERVICE" in flags:
            classification = "Work Order Mismatch"
            workflow_state = "REJECT"
        elif (
            "QUANTITY_EXCEEDS_WO" in flags
            or "RATE_EXCEEDS_WO" in flags
            or "LINE_AMOUNT_EXCEEDS_WO" in flags
            or comparison.financial_status in {"OVERBILLED", "CURRENCY_MISMATCH"}
        ):
            classification = "Financial / Overbilling Discrepancy"
            workflow_state = "REJECT"
        elif comparison.tax_status == "MISMATCH" or comparison.financial_status == "ARITHMETIC_ERROR":
            classification = "Tax Mismatch"
            workflow_state = "REJECT"
        elif comparison.contract_status in {"RATE_MISMATCH", "EXPIRED"}:
            classification = "Contract / Rate Mismatch"
            workflow_state = "REJECT"
        # ------------------------------------------------------------------
        # 2. HOLD: Missing/waiting WO, incomplete fields, branch/ticket/completion
        #    warnings, synthetic/not-payable markers, or uncertain matches
        # ------------------------------------------------------------------
        elif comparison.completeness_status == "FAIL":
            classification = "Missing Information"
            workflow_state = "HOLD"
        elif "WO_NOT_FOUND" in flags or "WO_REFERENCE_MISSING" in flags:
            classification = "Work Order Mismatch"
            workflow_state = "HOLD"
        elif "BRANCH_OR_TICKET_REVIEW" in flags or comparison.branch_status in {"REVIEW", "MISMATCH"}:
            classification = "Pending Completion"
            workflow_state = "HOLD"
        elif comparison.completion_status in {"REVIEW", "PENDING", "MISSING_EVIDENCE"} or (
            work_order and not semantic.get("completion_substantiated", True)
        ):
            classification = "Pending Completion"
            workflow_state = "HOLD"
        elif comparison.non_payable_marker_detected:
            classification = "Low Extraction Confidence"
            workflow_state = "HOLD"
        elif "AMBIGUOUS_SERVICE_MATCH" in flags or (
            comparison.authorized_service_status == "NOT_APPLICABLE" and not semantic.get("description_match", True)
        ):
            classification = "Work Order Mismatch"
            workflow_state = "HOLD"
        elif comparison.date_status in {"RETROSPECTIVE", "EXPIRED", "OUT_OF_WINDOW", "INVALID"}:
            classification = "Work Order Mismatch"
            workflow_state = "REJECT" if failures else "HOLD"
        elif comparison.contract_status == "TERMS_MISMATCH":
            classification = "Contract / Rate Mismatch"
            workflow_state = "HOLD"
        elif (
            comparison.vendor_match_status == "UNCERTAIN"
            or comparison.customer_match_status == "UNCERTAIN"
            or "LOW_WO_REF_CONFIDENCE" in flags
            or comparison.completeness_status == "REVIEW"
        ):
            classification = "Low Extraction Confidence"
            workflow_state = "HOLD"
        elif (
            comparison.bank_detail_change_detected
            or "OVERSIZED_PAYMENT_ESCALATION" in flags
            or comparison.financial_status == "PARTIAL_BILLING"
            or comparison.duplicate_status == "REPEATED_WO_BILLING"
        ):
            classification = "Financial / Overbilling Discrepancy"
            workflow_state = "HOLD"
        elif float(semantic.get("description_match_confidence", 1.0)) < float(
            self.policy.semantic_policy.get("min_semantic_confidence", 0.70)
        ):
            classification = "Work Order Mismatch"
            workflow_state = "HOLD"
        # ------------------------------------------------------------------
        # 3. APPROVE (AUTO_APPROVE): All deterministic, completion, branch &
        #    authenticity checks passed
        # ------------------------------------------------------------------
        else:
            classification = "Straight-Through Payable"
            workflow_state = "AUTO_APPROVE"

        # Construct evidence-based rationale from actual check results
        passed_checks = [c.name for c in comparison.checks if c.status == "PASS"]
        rationale_parts: list[str] = [
            f"Classification '{classification}' (Decision: {workflow_state})."
        ]
        if passed_checks:
            rationale_parts.append("Passed checks: " + ", ".join(passed_checks) + ".")
        if failures:
            rationale_parts.append("Hard validation failures: " + " | ".join(failures))
        if warnings:
            rationale_parts.append("Review / hold reasons: " + " | ".join(warnings))
        if semantic.get("missing_completion_evidence"):
            rationale_parts.append(
                "Missing completion evidence: " + ", ".join(semantic["missing_completion_evidence"]) + "."
            )
        if semantic.get("unauthorized_services"):
            rationale_parts.append(
                "Unauthorized services flagged: " + ", ".join(semantic["unauthorized_services"])
            )
        if not failures and not warnings:
            rationale_parts.append(
                f"WO {comparison.wo_number} (v{comparison.wo_version_used}) verified; "
                "vendor, customer, scope, quantities, unit rates, totals, branch, and completion all passed."
            )

        rationale = " ".join(rationale_parts).strip()

        # Generate full SAP Payment Request JSON ONLY when AUTO_APPROVE
        fields = (extraction or {}).get("fields") or {}
        inv_num = (
            (fields.get("invoice_number") or {}).get("value")
            if isinstance(fields.get("invoice_number"), dict)
            else None
        )
        inv_date = (
            (fields.get("invoice_date") or {}).get("value")
            if isinstance(fields.get("invoice_date"), dict)
            else None
        )
        inv_vendor = (
            (fields.get("supplier_name") or {}).get("value")
            if isinstance(fields.get("supplier_name"), dict)
            else None
        )
        line_items = (extraction or {}).get("line_items") or []

        if workflow_state == "AUTO_APPROVE":
            payment_request = {
                "sap_payment_generated": True,
                "case_id": case_id,
                "invoice_number": inv_num,
                "invoice_date": inv_date,
                "work_order_number": comparison.wo_number,
                "work_order_version": comparison.wo_version_used,
                "contract_reference": work_order.get("contract_reference") if work_order else None,
                "supplier_id": (supplier or {}).get("supplier_id") or (work_order or {}).get("supplier_id"),
                "vendor": inv_vendor or (work_order or {}).get("vendor_name"),
                "customer": (work_order or {}).get("customer_name"),
                "currency": comparison.currency,
                "invoice_amount": comparison.invoice_amount,
                "approved_work_order_amount": comparison.approved_amount,
                "payment_amount_requested": comparison.invoice_amount,
                "tax_amount": comparison.tax_amount,
                "accounting_unit": (gl_mapping or {}).get("accounting_unit"),
                "gl_account": (gl_mapping or {}).get("gl_account"),
                "cost_center": (gl_mapping or {}).get("cost_center"),
                "approver": (gl_mapping or {}).get("approver_name"),
                "approver_role": (gl_mapping or {}).get("approver_role"),
                "line_items": line_items,
                "attachments": [filename],
                "validation_status": workflow_state,
                "classification": classification,
                "flags": sorted(flags),
                "validation_evidence": {
                    "completeness_status": comparison.completeness_status,
                    "vendor_match_status": comparison.vendor_match_status,
                    "customer_match_status": comparison.customer_match_status,
                    "authorized_service_status": comparison.authorized_service_status,
                    "date_status": comparison.date_status,
                    "financial_status": comparison.financial_status,
                    "tax_status": comparison.tax_status,
                    "contract_status": comparison.contract_status,
                    "duplicate_status": comparison.duplicate_status,
                    "completion_status": comparison.completion_status,
                    "branch_status": comparison.branch_status,
                    "guardrails_passed": True,
                },
            }
        else:
            payment_request = {
                "sap_payment_generated": False,
                "classification": classification,
                "validation_status": workflow_state,
                "case_id": case_id,
                "invoice_number": inv_num,
                "work_order_number": comparison.wo_number,
                "vendor": inv_vendor or (work_order or {}).get("vendor_name"),
                "currency": comparison.currency,
                "invoice_amount": comparison.invoice_amount,
                "approved_work_order_amount": comparison.approved_amount,
                "payment_amount_requested": None,
                "flags": sorted(flags),
                "reason": "; ".join(failures or warnings) or f"Classified as {classification}",
            }

        return ClassificationDecision(
            classification=classification,
            workflow_state=workflow_state,
            rationale=rationale,
            payment_request=payment_request,
        )
