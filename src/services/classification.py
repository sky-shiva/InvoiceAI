"""Configurable classification engine and SAP-ready Payment Request builder."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config.settings import PolicyConfig, Settings, get_policy, get_settings
from src.services.comparison import ComparisonReport


@dataclass
class ClassificationDecision:
    classification: str
    workflow_state: str  # AUTO_APPROVE | NEEDS_REVIEW | HOLD | REJECT
    rationale: str
    payment_request: dict[str, Any]


class ClassificationEngine:
    """
    Maps deterministic comparison + semantic AI results to official UC05 Excel
    Classification categories while maintaining separate workflow states.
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
    ) -> ClassificationDecision:
        flags = set(comparison.flags)
        failures = list(comparison.hard_failures)
        warnings = list(comparison.warnings)

        # 1. Determine official Classification category & workflow state
        # Deterministic failures ALWAYS take precedence; LLM can never override.
        if comparison.duplicate_status in {"HASH_DUPLICATE", "INVOICE_DUPLICATE"}:
            classification = "Duplicate Invoice"
            workflow_state = "REJECT"
        elif comparison.completeness_status == "FAIL":
            classification = "Missing Information"
            workflow_state = "NEEDS_REVIEW"
        elif "WO_NOT_FOUND" in flags or any(
            f in flags for f in ("WO_CANCELLED", "WO_CLOSED", "WO_REJECTED", "WO_EXPIRED", "WO_INVALID_STATUS", "WO_REFERENCE_MISSING")
        ):
            classification = "Work Order Mismatch"
            workflow_state = "HOLD"
        elif comparison.vendor_match_status == "MISMATCH" or "SUPPLIER_INACTIVE" in flags:
            classification = "Vendor Mismatch"
            workflow_state = "HOLD"
        elif comparison.financial_status in {"OVERBILLED", "CURRENCY_MISMATCH"} or "QUANTITY_EXCEEDS_WO" in flags:
            classification = "Financial / Overbilling Discrepancy"
            workflow_state = "HOLD"
        elif comparison.tax_status == "MISMATCH" or comparison.financial_status == "ARITHMETIC_ERROR":
            classification = "Tax Mismatch"
            workflow_state = "HOLD" if failures else "NEEDS_REVIEW"
        elif comparison.contract_status in {"RATE_MISMATCH", "EXPIRED"}:
            classification = "Contract / Rate Mismatch"
            workflow_state = "HOLD"
        elif comparison.completion_status in {"PENDING", "MISSING_EVIDENCE"} or (
            work_order and not semantic.get("completion_substantiated", True)
        ):
            classification = "Pending Completion"
            workflow_state = "HOLD"
        elif comparison.date_status in {"RETROSPECTIVE", "EXPIRED", "OUT_OF_WINDOW", "INVALID"}:
            classification = "Work Order Mismatch"
            workflow_state = "HOLD" if failures else "NEEDS_REVIEW"
        elif comparison.contract_status == "TERMS_MISMATCH":
            classification = "Contract / Rate Mismatch"
            workflow_state = "NEEDS_REVIEW"
        elif comparison.vendor_match_status == "UNCERTAIN" or "LOW_WO_REF_CONFIDENCE" in flags:
            classification = "Low Extraction Confidence"
            workflow_state = "NEEDS_REVIEW"
        elif comparison.bank_detail_change_detected or "OVERSIZED_PAYMENT_ESCALATION" in flags:
            classification = "Financial / Overbilling Discrepancy"
            workflow_state = "NEEDS_REVIEW"
        elif comparison.financial_status == "PARTIAL_BILLING":
            classification = "Financial / Overbilling Discrepancy"
            workflow_state = "NEEDS_REVIEW"
        elif (
            comparison.completeness_status == "REVIEW"
            or comparison.non_payable_marker_detected
            or comparison.duplicate_status == "REPEATED_WO_BILLING"
            or (not semantic.get("description_match", True))
            or bool(semantic.get("unauthorized_services"))
            or float(semantic.get("description_match_confidence", 1.0))
            < float(self.policy.semantic_policy.get("min_semantic_confidence", 0.70))
        ):
            if semantic.get("unauthorized_services") or not semantic.get("description_match", True):
                classification = "Work Order Mismatch"
            else:
                classification = "Low Extraction Confidence"
            workflow_state = "NEEDS_REVIEW"
        else:
            classification = "Straight-Through Payable"
            workflow_state = "AUTO_APPROVE"

        # 2. Construct clear evidence-based rationale
        rationale_parts: list[str] = [
            f"Classification '{classification}' (Workflow: {workflow_state})."
        ]
        if failures:
            rationale_parts.append("Hard validation failures: " + " | ".join(failures))
        if warnings:
            rationale_parts.append("Review flags: " + " | ".join(warnings))
        if semantic.get("unauthorized_services"):
            rationale_parts.append(
                "Unauthorized services flagged: " + ", ".join(semantic["unauthorized_services"])
            )
        if semantic.get("professional_rationale"):
            rationale_parts.append(str(semantic["professional_rationale"]))
        if not failures and not warnings:
            rationale_parts.append(
                f"WO {comparison.wo_number} (v{comparison.wo_version_used}) verified; "
                f"vendor, dates, currency, totals, contract rates, and completion records all passed."
            )

        rationale = " ".join(rationale_parts).strip()

        # 3. Build SAP-ready Payment Request JSON (never invent missing fields -> use None/null)
        fields = (extraction or {}).get("fields") or {}
        inv_num = (fields.get("invoice_number") or {}).get("value") if isinstance(fields.get("invoice_number"), dict) else None
        inv_date = (fields.get("invoice_date") or {}).get("value") if isinstance(fields.get("invoice_date"), dict) else None
        inv_vendor = (fields.get("supplier_name") or {}).get("value") if isinstance(fields.get("supplier_name"), dict) else None
        line_items = (extraction or {}).get("line_items") or []

        payment_requested: str | None = None
        if workflow_state in {"AUTO_APPROVE", "NEEDS_REVIEW"} and comparison.invoice_amount is not None:
            payment_requested = comparison.invoice_amount

        payment_request = {
            "case_id": case_id,
            "invoice_number": inv_num,
            "invoice_date": inv_date,
            "work_order_number": comparison.wo_number,
            "work_order_version": comparison.wo_version_used,
            "contract_reference": work_order.get("contract_reference") if work_order else None,
            "supplier_id": (supplier or {}).get("supplier_id") or (work_order or {}).get("supplier_id"),
            "vendor": inv_vendor or (work_order or {}).get("vendor_name"),
            "currency": comparison.currency,
            "invoice_amount": comparison.invoice_amount,
            "approved_work_order_amount": comparison.approved_amount,
            "payment_amount_requested": payment_requested,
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
            "flags": comparison.flags,
            "validation_evidence": {
                "completeness_status": comparison.completeness_status,
                "vendor_match_status": comparison.vendor_match_status,
                "date_status": comparison.date_status,
                "financial_status": comparison.financial_status,
                "tax_status": comparison.tax_status,
                "contract_status": comparison.contract_status,
                "duplicate_status": comparison.duplicate_status,
                "completion_status": comparison.completion_status,
            },
        }

        return ClassificationDecision(
            classification=classification,
            workflow_state=workflow_state,
            rationale=rationale,
            payment_request=payment_request,
        )
