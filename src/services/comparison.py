"""Deterministic Python business verification engine (Decimal-safe, role-aware, item-level)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from rapidfuzz import fuzz

from config.settings import PolicyConfig, Settings, get_policy, get_settings
from extractor import DATE_FORMATS, parse_amount


BANK_CHANGE_RE = re.compile(
    r"\b(bank\s*(?:detail|account|routing|info|information)?\s*(?:change|updated|new)|"
    r"new\s*(?:bank|remit|iban|account|routing)|updated\s*remittance)\b",
    re.I,
)

SENSITIVE_RE = re.compile(
    r"\b(?:\d{4}[-\s]?){3}\d{4}\b|\b\d{3}-\d{2}-\d{4}\b"
)

LEGAL_SUFFIX_RE = re.compile(
    r"\b(corporation|corp|incorporated|inc|limited|ltd|llc|llp|lp|plc|co|company|gmbh|pty|sarl|bv|nv)\b",
    re.I,
)

DOC_WARNING_RE = re.compile(
    r"\b(SYNTHETIC(?:\s+TEST|\s+TRAINING)?(?:\s+DOCUMENT)?|NOT\s+PAYABLE|NOT\s+FOR\s+PAYMENT|"
    r"NON-?PAYABLE|SAMPLE(?:\s+INVOICE)?|DRAFT|PRO-?FORMA|SPECIMEN|VOIDED?)\b",
    re.I,
)

BRANCH_WARNING_RE = re.compile(
    r"(?:may\s+belong\s+to\s+another\s+branch|another\s+branch|different\s+branch|"
    r"wrong\s+branch|branch\s+mismatch|wrong\s+site|ticket\s+(?:may\s+)?(?:not\s+match|mismatch|belongs\s+to)|"
    r"field\s+ticket\s+missing|unsigned\s+(?:field\s+)?ticket|not\s+signed)",
    re.I,
)

FIELD_TICKET_RE = re.compile(
    r"\b(?:field\s*ticket(?:\s*ref(?:erence)?)?[:\s#]*|)(FT[-_/]?[A-Z0-9\-]{2,})\b",
    re.I,
)

_TAX_WORD_RE = re.compile(r"\b(tax|vat|gst|hst)\b", re.I)
_ROW_EVIDENCE_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s*\|\s*[$€£]?\d")


def redact_sensitive_text(text: str | None) -> str:
    """Mask card/SSN-like sequences before storing or displaying audit logs."""
    if not text:
        return ""
    return SENSITIVE_RE.sub("[REDACTED]", text)


def normalize_company_name(name: str | None) -> str:
    """Normalize company name by removing case, punctuation, extra spaces, and legal suffixes."""
    if not name:
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", name.lower())
    cleaned = LEGAL_SUFFIX_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def compare_company_names(name_a: str | None, name_b: str | None) -> float:
    """Compare two company names using normalized equality + token sort ratio."""
    na = normalize_company_name(name_a)
    nb = normalize_company_name(name_b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 100.0
    return round(float(fuzz.token_sort_ratio(na, nb)), 2)


def normalize_service_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[^\w\s\-]", " ", text.lower()).replace("-", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_date_obj(value: str | None) -> date | None:
    """Parse flexible invoice/WO date string into a datetime.date."""
    if not value or not isinstance(value, str):
        return None
    cleaned = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", value.strip(), flags=re.I)
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(cleaned, fmt).date()
        except ValueError:
            continue
    return None


def _get_field(fields: dict[str, Any], *names: str) -> tuple[str | None, float]:
    """Read first matching field value and confidence from dynamic extractor fields."""
    for name in names:
        entry = fields.get(name)
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"]).strip(), float(entry.get("confidence") or 0.0)
    return None, 0.0


def _to_decimal(val: Any) -> Decimal | None:
    if val is None:
        return None
    if isinstance(val, Decimal):
        return val
    return parse_amount(str(val))


def _within_tolerance(
    a: Decimal, b: Decimal, fixed_tol: Decimal, pct_tol: Decimal
) -> bool:
    allowed = max(fixed_tol, abs(b) * pct_tol)
    return abs(a - b) <= allowed


def _parse_pipe_rows_from_doc(doc_text: str) -> list[dict[str, Any]]:
    """Parse structured billing rows from raw PDF text when available."""
    rows: list[dict[str, Any]] = []
    skip_re = re.compile(
        r"^(?:service\s*item|item|description|qty|quantity|sub-?total|total|grand\s*total|authorized\s*estimate|tax)$",
        re.I,
    )
    for line in doc_text.splitlines():
        parts = [p.strip() for p in line.split("|") if p.strip()]
        if len(parts) < 4:
            continue
        desc = parts[0]
        if not desc or skip_re.match(desc):
            continue
        q = parse_amount(parts[-3])
        r = parse_amount(parts[-2])
        a = parse_amount(parts[-1])
        if None in (q, r, a) or q <= 0 or r < 0 or a < 0:
            continue
        if abs((q * r).quantize(Decimal("0.01")) - a.quantize(Decimal("0.01"))) <= Decimal("0.05"):
            rows.append(
                {
                    "description": desc,
                    "quantity": q,
                    "unit_rate": r,
                    "line_amount": a,
                }
            )
    return rows


def _reconcile_invoice_lines_and_tax(
    fields: dict[str, Any],
    raw_items: list[dict[str, Any]],
    doc_text: str,
    wo_items: list[dict[str, Any]],
    inv_total: Decimal | None,
) -> tuple[list[dict[str, Any]], Decimal | None, Decimal | None, list[str]]:
    """
    Normalize invoice line items and protect against OCR misclassifying a second billing
    row (e.g. '1 | $120.00 | $120.00') as tax_amount when no tax label exists.
    """
    notes: list[str] = []
    normalized: list[dict[str, Any]] = []

    for li in raw_items or []:
        desc = str(li.get("description") or li.get("service") or li.get("item") or "").strip()
        qty = _to_decimal(li.get("quantity") or li.get("qty"))
        rate = _to_decimal(li.get("unit_rate") or li.get("unit_price") or li.get("rate"))
        amt = _to_decimal(li.get("line_amount") or li.get("amount") or li.get("total"))
        if desc or amt is not None:
            normalized.append(
                {
                    "description": desc,
                    "quantity": qty,
                    "unit_rate": rate,
                    "line_amount": amt,
                }
            )

    # Recover any missed billing rows from raw doc_text if present
    if doc_text:
        doc_rows = _parse_pipe_rows_from_doc(doc_text)
        for dr in doc_rows:
            already = any(
                normalize_service_text(ni["description"]) == normalize_service_text(dr["description"])
                and ni["line_amount"] == dr["line_amount"]
                for ni in normalized
            )
            if not already:
                normalized.append(dr)
                notes.append(f"Recovered billing row '{dr['description']}' from PDF table text.")

    inv_subtotal = _to_decimal((_get_field(fields, "subtotal"))[0])
    tax_entry = fields.get("tax_amount")
    inv_tax = _to_decimal(tax_entry.get("value")) if isinstance(tax_entry, dict) else None
    tax_evidence = str(tax_entry.get("evidence") or "") if isinstance(tax_entry, dict) else ""

    # Detect OCR/LLM mislabeling a line item row as tax_amount:
    # Only triggers if tax_amount evidence is a table row (e.g. "1 | $120.00 | $120.00")
    # with NO tax/vat/gst word in evidence or doc_text, AND a WO item matches that exact amount.
    if (
        inv_tax is not None
        and inv_total is not None
        and _ROW_EVIDENCE_RE.search(tax_evidence)
        and not _TAX_WORD_RE.search(tax_evidence)
        and (not doc_text or not _TAX_WORD_RE.search(doc_text))
    ):
        line_sum = sum((ni["line_amount"] for ni in normalized if ni["line_amount"] is not None), Decimal("0.00"))
        if abs((line_sum + inv_tax) - inv_total) <= Decimal("0.05"):
            matched_wo_item = next(
                (
                    wi
                    for wi in wo_items
                    if abs(Decimal(str(wi["line_amount"])) - inv_tax) <= Decimal("0.05")
                    and not any(
                        normalize_service_text(ni["description"]) == normalize_service_text(wi["description"])
                        for ni in normalized
                    )
                ),
                None,
            )
            if matched_wo_item is not None:
                parts = [p.strip() for p in tax_evidence.split("|")]
                qty_ev = parse_amount(parts[0]) if len(parts) >= 3 else Decimal(str(matched_wo_item["quantity"]))
                rate_ev = parse_amount(parts[1]) if len(parts) >= 3 else Decimal(str(matched_wo_item["unit_price"]))
                normalized.append(
                    {
                        "description": matched_wo_item["description"],
                        "quantity": qty_ev or Decimal("1"),
                        "unit_rate": rate_ev or inv_tax,
                        "line_amount": inv_tax,
                    }
                )
                notes.append(
                    f"Reclassified mislabeled row '{tax_evidence}' from tax_amount to billing item '{matched_wo_item['description']}'."
                )
                inv_tax = None
                inv_subtotal = inv_total

    return normalized, inv_subtotal, inv_tax, notes


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | REVIEW | FAIL | FLAG
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComparisonReport:
    completeness_status: str  # PASS | REVIEW | FAIL
    wo_found: bool
    wo_number: str | None
    wo_version_used: int | None
    vendor_match_status: str  # MATCH | UNCERTAIN | MISMATCH | MISSING
    vendor_similarity_score: float
    customer_match_status: str  # MATCH | UNCERTAIN | MISMATCH | NOT_APPLICABLE
    customer_similarity_score: float
    date_status: str  # PASS | RETROSPECTIVE | EXPIRED | OUT_OF_WINDOW | INVALID
    financial_status: str  # PASS | PARTIAL_BILLING | OVERBILLED | CURRENCY_MISMATCH | ARITHMETIC_ERROR | MISSING
    tax_status: str  # PASS | MISMATCH | NOT_APPLICABLE
    contract_status: str  # PASS | RATE_MISMATCH | TERMS_MISMATCH | EXPIRED | NO_CONTRACT
    duplicate_status: str  # NONE | HASH_DUPLICATE | INVOICE_DUPLICATE | REPEATED_WO_BILLING
    authorized_service_status: str  # PASS | AMBIGUOUS | UNAUTHORIZED | NOT_APPLICABLE
    completion_status: str  # COMPLETED | REVIEW | MISSING_EVIDENCE | NOT_APPLICABLE
    branch_status: str  # PASS | REVIEW | MISMATCH | NOT_APPLICABLE
    bank_detail_change_detected: bool
    non_payable_marker_detected: bool
    document_warnings: list[str]
    invoice_amount: str | None
    approved_amount: str | None
    subtotal_amount: str | None
    tax_amount: str | None
    cumulative_billed_before: str
    cumulative_billed_after: str | None
    currency: str | None
    line_item_matches: list[dict[str, Any]] = field(default_factory=list)
    hard_failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    checks: list[CheckResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["checks"] = [asdict(c) for c in self.checks]
        return data


class InvoiceComparisonEngine:
    """Runs all deterministic validation rules against Work Order, Supplier, Contract & History."""

    def __init__(
        self,
        settings: Settings | None = None,
        policy: PolicyConfig | None = None,
    ):
        self.settings = settings or get_settings()
        self.policy = policy or get_policy()

    def compare(
        self,
        extraction: dict[str, Any],
        work_order: dict[str, Any] | None,
        supplier: dict[str, Any] | None,
        contract: dict[str, Any] | None,
        duplicates: dict[str, list[dict[str, Any]]],
        cumulative_billed_before: Decimal,
    ) -> ComparisonReport:
        fields = extraction.get("fields") or {}
        raw_line_items = extraction.get("line_items") or []
        doc_text = str(extraction.get("document_text") or "")
        ext_conf = extraction.get("extraction_confidence") or {}
        ext_score = float(ext_conf.get("score") or 0.0)
        ext_needs_review = bool(ext_conf.get("needs_review", True))
        ext_issues = [str(i) for i in (ext_conf.get("issues") or [])]

        ver_cfg = self.policy.verification
        date_cfg = self.policy.date_policy
        cnt_cfg = self.policy.contract_policy

        min_wo_conf = float(ver_cfg.get("min_wo_reference_confidence", self.settings.min_wo_ref_confidence))
        min_ext_conf = float(ver_cfg.get("min_extraction_confidence", self.settings.review_threshold))
        fixed_tol = Decimal(str(ver_cfg.get("amount_tolerance_fixed", "0.02")))
        pct_tol = Decimal(str(ver_cfg.get("amount_tolerance_pct", "0.005")))
        auto_max_amt = Decimal(str(ver_cfg.get("auto_approve_max_amount", "5000.00")))

        checks: list[CheckResult] = []
        hard_failures: list[str] = []
        warnings: list[str] = []
        flags: list[str] = []

        # Extract core dynamic fields safely
        inv_num, inv_num_conf = _get_field(fields, "invoice_number", "inv_number", "invoice_no")
        inv_date_raw, _ = _get_field(fields, "invoice_date", "issue_date", "date")
        supplier_name, sup_conf = _get_field(fields, "supplier_name", "vendor_name", "seller_name", "issued_by")
        customer_name, _ = _get_field(fields, "bill_to_name", "customer_name", "billed_to", "client_name")
        wo_ref, wo_ref_conf = _get_field(
            fields,
            "work_order_reference",
            "work_order_number",
            "work_order",
            "wo_number",
            "wo_reference",
            "wo_id",
        )
        inv_currency, _ = _get_field(fields, "currency")
        total_raw, total_conf = _get_field(fields, "total_amount", "amount_due")
        service_date_raw, _ = _get_field(fields, "service_date")
        payment_terms_raw, _ = _get_field(fields, "payment_terms")
        doc_warning_raw, _ = _get_field(fields, "document_warning")
        inv_branch_raw, _ = _get_field(fields, "service_location", "branch_name", "site", "site_location")
        inv_notes_raw, _ = _get_field(fields, "completion_notes", "technician_notes", "notes", "service_record")

        inv_total = _to_decimal(total_raw)
        inv_currency = (inv_currency or (work_order["currency"] if work_order else "USD")).upper()
        wo_items = (work_order or {}).get("items") or []

        line_items, inv_subtotal, inv_tax, recon_notes = _reconcile_invoice_lines_and_tax(
            fields=fields,
            raw_items=raw_line_items,
            doc_text=doc_text,
            wo_items=wo_items,
            inv_total=inv_total,
        )

        # ------------------------------------------------------------------
        # 1. Document Authenticity / Warning Detection (Separate from financial)
        # ------------------------------------------------------------------
        detected_warnings: list[str] = []
        if doc_warning_raw:
            detected_warnings.append(doc_warning_raw)
        if work_order and work_order.get("document_warning"):
            detected_warnings.append(str(work_order["document_warning"]))
        for iss in ext_issues:
            if DOC_WARNING_RE.search(iss):
                detected_warnings.append(iss)
        if doc_text:
            for m in DOC_WARNING_RE.finditer(doc_text):
                detected_warnings.append(m.group(0).strip())
        detected_warnings = list(dict.fromkeys(detected_warnings))
        non_payable = len(detected_warnings) > 0

        if non_payable:
            flags.append("NON_PAYABLE_MARKER")
            msg = f"Document marked with authenticity/non-payable warning: {'; '.join(detected_warnings)}"
            if cnt_cfg.get("treat_non_payable_marker_as_review", True):
                warnings.append(msg)
            checks.append(CheckResult("Document Authenticity", "FLAG", msg, {"markers": detected_warnings}))
        else:
            checks.append(CheckResult("Document Authenticity", "PASS", "No synthetic, draft, or non-payable markers detected."))

        # ------------------------------------------------------------------
        # 2. Completeness & Extraction Quality Check
        # ------------------------------------------------------------------
        missing_mandatory = []
        if not inv_num:
            missing_mandatory.append("invoice_number")
        if not inv_date_raw:
            missing_mandatory.append("invoice_date")
        if not supplier_name:
            missing_mandatory.append("supplier_name")
        if not wo_ref:
            missing_mandatory.append("work_order_reference")
        if inv_total is None:
            missing_mandatory.append("total_amount")

        bank_change_detected = any(
            BANK_CHANGE_RE.search(str(v.get("value", "")))
            for v in fields.values()
            if isinstance(v, dict)
        ) or any("bank" in k.lower() and "change" in k.lower() for k in fields)
        if bank_change_detected:
            flags.append("BANK_DETAIL_CHANGE")
            warnings.append("Bank detail change indicator detected; requires manual treasury verification.")

        if missing_mandatory:
            completeness_status = "FAIL"
            msg = f"Missing mandatory fields: {', '.join(missing_mandatory)}"
            hard_failures.append(msg)
            flags.append("MISSING_MANDATORY_FIELDS")
            checks.append(CheckResult("Completeness Validation", "FAIL", msg, {"missing": missing_mandatory}))
        elif ext_score < min_ext_conf or total_conf < 0.6 or inv_num_conf < 0.6:
            completeness_status = "REVIEW"
            msg = f"Extraction requires review (score={ext_score:.2f}, total_conf={total_conf:.2f})."
            warnings.append(msg)
            flags.append("LOW_EXTRACTION_CONFIDENCE")
            checks.append(CheckResult("Completeness Validation", "REVIEW", msg, {"score": ext_score}))
        else:
            # Note: ext_needs_review caused purely by a document warning marker (e.g. NOT FOR PAYMENT)
            # is already tracked separately under Document Authenticity so completeness stays PASS.
            completeness_status = "PASS"
            checks.append(
                CheckResult("Completeness Validation", "PASS", f"All mandatory fields extracted (score={ext_score:.2f}).")
            )

        # ------------------------------------------------------------------
        # 3. Work Order Existence & Lifecycle Status
        # ------------------------------------------------------------------
        wo_found = work_order is not None
        wo_version = int(work_order["version"]) if work_order else None
        wo_approved_amt = Decimal(str(work_order["approved_amount"])) if work_order else None

        if not wo_ref:
            flags.append("WO_REFERENCE_MISSING")
            checks.append(CheckResult("Work Order Verification", "FAIL", "No Work Order reference found on invoice."))
        elif wo_ref_conf < min_wo_conf:
            flags.append("LOW_WO_REF_CONFIDENCE")
            warnings.append(
                f"Work Order reference '{wo_ref}' has low extraction confidence ({wo_ref_conf:.2f} < {min_wo_conf:.2f})."
            )
            checks.append(
                CheckResult(
                    "Work Order Verification",
                    "REVIEW",
                    f"Work Order reference '{wo_ref}' confidence ({wo_ref_conf:.2f}) below threshold.",
                )
            )

        if wo_ref and not wo_found:
            inv_label = inv_num or "this invoice"
            msg = (
                f"Work order not found for invoice {inv_label}: "
                f"referenced Work Order '{wo_ref}' does not exist in the database."
            )
            hard_failures.append(msg)
            flags.append("WO_NOT_FOUND")
            checks.append(CheckResult("Work Order Verification", "FAIL", msg))
        elif work_order:
            wo_status = str(work_order["status"]).upper()
            if wo_status in {"CANCELLED", "REJECTED"}:
                msg = f"Work Order {work_order['wo_number']} is {wo_status} and cannot be billed."
                hard_failures.append(msg)
                flags.append(f"WO_{wo_status}")
                checks.append(CheckResult("Work Order Verification", "FAIL", msg))
            elif wo_status == "EXPIRED":
                msg = f"Work Order {work_order['wo_number']} is EXPIRED."
                hard_failures.append(msg)
                flags.append("WO_EXPIRED")
                checks.append(CheckResult("Work Order Verification", "FAIL", msg))
            elif wo_status not in {"APPROVED", "IN_PROGRESS", "ACTIVE", "COMPLETED", "CLOSED"}:
                msg = f"Work Order {work_order['wo_number']} has non-payable status '{wo_status}'."
                hard_failures.append(msg)
                flags.append("WO_INVALID_STATUS")
                checks.append(CheckResult("Work Order Verification", "FAIL", msg))
            else:
                checks.append(
                    CheckResult(
                        "Work Order Verification",
                        "PASS",
                        f"Work Order {work_order['wo_number']} (v{wo_version}) found with status {wo_status}.",
                    )
                )

        # ------------------------------------------------------------------
        # 4. Role-Aware Vendor & Customer Matching (Normalized)
        # ------------------------------------------------------------------
        vendor_match_status = "MISSING"
        vendor_similarity = 0.0
        auto_thresh = 90.0
        rev_thresh = 75.0

        if supplier_name and work_order:
            wo_vendor = str(work_order["vendor_name"]).strip()
            vendor_similarity = compare_company_names(supplier_name, wo_vendor)
            if vendor_similarity >= auto_thresh and sup_conf >= 0.70:
                vendor_match_status = "MATCH"
                checks.append(
                    CheckResult(
                        "Vendor Verification",
                        "PASS",
                        f"Invoice supplier '{supplier_name}' matches WO assigned vendor '{wo_vendor}' ({vendor_similarity}%).",
                    )
                )
            elif vendor_similarity >= rev_thresh:
                vendor_match_status = "UNCERTAIN"
                msg = (
                    f"Uncertain vendor match: invoice='{supplier_name}' vs "
                    f"WO assigned vendor='{wo_vendor}' ({vendor_similarity}% normalized similarity)."
                )
                warnings.append(msg)
                flags.append("VENDOR_UNCERTAIN")
                checks.append(CheckResult("Vendor Verification", "REVIEW", msg))
            else:
                vendor_match_status = "MISMATCH"
                msg = (
                    f"Vendor mismatch: invoice supplier '{supplier_name}' does not match "
                    f"WO assigned vendor '{wo_vendor}' ({vendor_similarity}% normalized similarity)."
                )
                hard_failures.append(msg)
                flags.append("VENDOR_MISMATCH")
                checks.append(CheckResult("Vendor Verification", "FAIL", msg))
        elif not supplier_name:
            vendor_match_status = "MISSING"
            checks.append(CheckResult("Vendor Verification", "FAIL", "Supplier name missing on invoice."))

        # Customer / Bill-To verification (Invoice Customer <-> WO Requested By)
        customer_match_status = "NOT_APPLICABLE"
        customer_similarity = 0.0
        wo_customer = (work_order or {}).get("customer_name")
        if work_order and wo_customer and customer_name:
            customer_similarity = compare_company_names(customer_name, wo_customer)
            if customer_similarity >= auto_thresh:
                customer_match_status = "MATCH"
                checks.append(
                    CheckResult(
                        "Customer Verification",
                        "PASS",
                        f"Invoice bill-to '{customer_name}' matches WO requested-by '{wo_customer}' ({customer_similarity}%).",
                    )
                )
            elif customer_similarity >= rev_thresh:
                customer_match_status = "UNCERTAIN"
                msg = f"Uncertain customer match: invoice='{customer_name}' vs WO='{wo_customer}' ({customer_similarity}%)."
                warnings.append(msg)
                flags.append("CUSTOMER_UNCERTAIN")
                checks.append(CheckResult("Customer Verification", "REVIEW", msg))
            else:
                customer_match_status = "MISMATCH"
                msg = f"Customer mismatch: invoice bill-to '{customer_name}' vs WO requested-by '{wo_customer}' ({customer_similarity}%)."
                hard_failures.append(msg)
                flags.append("CUSTOMER_MISMATCH")
                checks.append(CheckResult("Customer Verification", "FAIL", msg))

        if supplier and str(supplier.get("status", "")).upper() != "ACTIVE":
            msg = f"Supplier {supplier['supplier_id']} is not ACTIVE ({supplier.get('status')})."
            hard_failures.append(msg)
            flags.append("SUPPLIER_INACTIVE")

        # ------------------------------------------------------------------
        # 5. Date & Retrospective Work Order Verification
        # ------------------------------------------------------------------
        inv_date_obj = parse_date_obj(inv_date_raw)
        svc_date_obj = parse_date_obj(service_date_raw) or inv_date_obj
        date_status = "PASS"

        if inv_date_raw and inv_date_obj is None:
            date_status = "INVALID"
            msg = f"Could not parse invoice date '{inv_date_raw}'."
            warnings.append(msg)
            flags.append("INVALID_INVOICE_DATE")
            checks.append(CheckResult("Date Verification", "REVIEW", msg))
        elif work_order and inv_date_obj:
            issue_d = parse_date_obj(work_order.get("issue_date"))
            start_d = parse_date_obj(work_order.get("start_date"))
            deadline_d = parse_date_obj(work_order.get("completion_deadline"))
            retro_policy = str(date_cfg.get("retrospective_wo_policy", "needs_review")).lower()

            if issue_d and inv_date_obj < issue_d:
                date_status = "RETROSPECTIVE"
                msg = (
                    f"Invoice date {inv_date_obj.isoformat()} precedes Work Order issue date "
                    f"{issue_d.isoformat()} (retrospective billing)."
                )
                if retro_policy == "reject":
                    hard_failures.append(msg)
                    checks.append(CheckResult("Date Verification", "FAIL", msg))
                elif retro_policy == "allow_if_marked_retrospective" and work_order.get("is_retrospective"):
                    warnings.append(msg + " Allowed by retrospective WO policy flag.")
                    checks.append(CheckResult("Date Verification", "PASS", msg + " (Retrospective flag active)"))
                else:
                    warnings.append(msg)
                    checks.append(CheckResult("Date Verification", "REVIEW", msg))
                flags.append("RETROSPECTIVE_WORK_ORDER")
            elif deadline_d and svc_date_obj and svc_date_obj > deadline_d:
                date_status = "EXPIRED"
                msg = (
                    f"Service/invoice date {svc_date_obj.isoformat()} is past Work Order "
                    f"completion deadline {deadline_d.isoformat()}."
                )
                if str(date_cfg.get("expired_wo_policy", "hold")).lower() == "reject":
                    hard_failures.append(msg)
                    checks.append(CheckResult("Date Verification", "FAIL", msg))
                else:
                    warnings.append(msg)
                    checks.append(CheckResult("Date Verification", "REVIEW", msg))
                flags.append("PAST_COMPLETION_DEADLINE")
            elif start_d and svc_date_obj and svc_date_obj < start_d:
                date_status = "OUT_OF_WINDOW"
                msg = f"Service date {svc_date_obj.isoformat()} is prior to Work Order start date {start_d.isoformat()}."
                warnings.append(msg)
                flags.append("BEFORE_START_DATE")
                checks.append(CheckResult("Date Verification", "REVIEW", msg))
            else:
                checks.append(
                    CheckResult(
                        "Date Verification",
                        "PASS",
                        f"Invoice date {inv_date_obj.isoformat()} falls within authorized Work Order lifecycle.",
                    )
                )

        # ------------------------------------------------------------------
        # 6. Item-Level Authorized Service, Quantity, Unit Rate & Financial Validation
        # ------------------------------------------------------------------
        financial_status = "PASS"
        tax_status = "NOT_APPLICABLE"
        authorized_service_status = "NOT_APPLICABLE"
        line_item_matches: list[dict[str, Any]] = []
        cum_after: Decimal | None = None

        if inv_total is None:
            financial_status = "MISSING"
            checks.append(CheckResult("Financial Verification", "FAIL", "Invoice total amount is missing or unparseable."))
        else:
            cum_after = cumulative_billed_before + inv_total

            # Item-level matching against Work Order items
            if work_order and wo_items and line_items:
                authorized_service_status = "PASS"
                matched_wo_qty: dict[int, Decimal] = {}
                matched_wo_amt: dict[int, Decimal] = {}
                item_failures = 0
                item_ambiguous = 0

                for idx, li in enumerate(line_items):
                    li_desc = li["description"]
                    li_qty = li["quantity"]
                    li_rate = li["unit_rate"]
                    li_amt = li["line_amount"]

                    # Line arithmetic: qty * rate == line_amount
                    if li_qty is not None and li_rate is not None and li_amt is not None:
                        if not _within_tolerance(li_qty * li_rate, li_amt, fixed_tol, pct_tol):
                            financial_status = "ARITHMETIC_ERROR"
                            msg = (
                                f"Line item '{li_desc}': quantity ({li_qty}) x unit rate ({li_rate:.2f}) "
                                f"!= line amount ({li_amt:.2f})."
                            )
                            hard_failures.append(msg)
                            flags.append("LINE_ARITHMETIC_ERROR")
                            checks.append(CheckResult("Line Arithmetic Check", "FAIL", msg))
                            item_failures += 1

                    # Find best matching Work Order item by normalized description
                    best_idx = -1
                    best_sim = 0.0
                    li_norm = normalize_service_text(li_desc)
                    for w_idx, wi in enumerate(wo_items):
                        wi_norm = normalize_service_text(wi.get("description"))
                        if not li_norm or not wi_norm:
                            continue
                        sim = 100.0 if li_norm == wi_norm else float(fuzz.token_set_ratio(li_norm, wi_norm))
                        if sim > best_sim:
                            best_sim = sim
                            best_idx = w_idx

                    if best_idx >= 0 and best_sim >= 70.0:
                        wi = wo_items[best_idx]
                        wo_q = Decimal(str(wi["quantity"]))
                        wo_r = Decimal(str(wi["unit_price"]))
                        wo_a = Decimal(str(wi["line_amount"]))

                        if li_qty is not None:
                            matched_wo_qty[best_idx] = matched_wo_qty.get(best_idx, Decimal("0")) + li_qty
                        if li_amt is not None:
                            matched_wo_amt[best_idx] = matched_wo_amt.get(best_idx, Decimal("0.00")) + li_amt

                        # Unit rate check (within contract/default tolerance)
                        var_pct = (
                            Decimal(str(contract.get("permitted_variance_pct", "0"))) / Decimal("100")
                            if contract
                            else pct_tol
                        )
                        max_rate = wo_r * (Decimal("1") + max(var_pct, pct_tol))
                        if li_rate is not None and li_rate > max_rate + fixed_tol:
                            msg = (
                                f"Unit rate exceeded for '{li_desc}': invoiced {li_rate:.2f} "
                                f"vs authorized {wo_r:.2f}."
                            )
                            hard_failures.append(msg)
                            flags.append("RATE_EXCEEDS_WO")
                            checks.append(CheckResult(f"Rate Check ({li_desc})", "FAIL", msg))
                            item_failures += 1

                        line_item_matches.append(
                            {
                                "invoice_item": li_desc,
                                "wo_item": wi["description"],
                                "similarity": round(best_sim, 1),
                                "invoiced_qty": str(li_qty) if li_qty is not None else None,
                                "authorized_qty": str(wo_q),
                                "invoiced_rate": f"{li_rate:.2f}" if li_rate is not None else None,
                                "authorized_rate": f"{wo_r:.2f}",
                                "status": "MATCHED",
                            }
                        )
                    elif best_sim >= 40.0 or (
                        work_order.get("authorized_scope")
                        and fuzz.token_set_ratio(li_norm, normalize_service_text(work_order["authorized_scope"])) >= 60
                    ):
                        authorized_service_status = "AMBIGUOUS"
                        item_ambiguous += 1
                        msg = (
                            f"Ambiguous service match for invoice line '{li_desc}' "
                            f"(best similarity {best_sim:.0f}%); requires human verification."
                        )
                        warnings.append(msg)
                        flags.append("AMBIGUOUS_SERVICE_MATCH")
                        checks.append(CheckResult("Authorized Service Matching", "REVIEW", msg))
                        line_item_matches.append(
                            {
                                "invoice_item": li_desc,
                                "wo_item": wo_items[best_idx]["description"] if best_idx >= 0 else None,
                                "similarity": round(best_sim, 1),
                                "status": "AMBIGUOUS",
                            }
                        )
                    else:
                        authorized_service_status = "UNAUTHORIZED"
                        item_failures += 1
                        msg = f"Unauthorized service '{li_desc}' is not covered by Work Order {work_order['wo_number']}."
                        hard_failures.append(msg)
                        flags.append("UNAUTHORIZED_SERVICE")
                        checks.append(CheckResult("Authorized Service Matching", "FAIL", msg))
                        line_item_matches.append(
                            {
                                "invoice_item": li_desc,
                                "wo_item": None,
                                "similarity": round(best_sim, 1),
                                "status": "UNAUTHORIZED",
                            }
                        )

                # Check aggregated quantities & line amounts per matched WO item
                for w_idx, agg_qty in matched_wo_qty.items():
                    wi = wo_items[w_idx]
                    wo_q = Decimal(str(wi["quantity"]))
                    if agg_qty > wo_q:
                        item_failures += 1
                        msg = (
                            f"Quantity exceeded for '{wi['description']}': "
                            f"invoiced {agg_qty} vs authorized {wo_q}."
                        )
                        hard_failures.append(msg)
                        flags.append("QUANTITY_EXCEEDS_WO")
                        checks.append(CheckResult(f"Quantity Check ({wi['description']})", "FAIL", msg))
                    else:
                        checks.append(
                            CheckResult(
                                f"Quantity Check ({wi['description']})",
                                "PASS",
                                f"Invoiced quantity ({agg_qty}) matches authorized quantity ({wo_q}).",
                            )
                        )

                for w_idx, agg_amt in matched_wo_amt.items():
                    wi = wo_items[w_idx]
                    wo_a = Decimal(str(wi["line_amount"]))
                    if agg_amt > wo_a + max(fixed_tol, wo_a * pct_tol):
                        item_failures += 1
                        msg = (
                            f"Line amount exceeded for '{wi['description']}': "
                            f"invoiced {agg_amt:.2f} vs authorized {wo_a:.2f}."
                        )
                        hard_failures.append(msg)
                        flags.append("LINE_AMOUNT_EXCEEDS_WO")
                        checks.append(CheckResult(f"Line Amount Check ({wi['description']})", "FAIL", msg))

                if item_failures == 0 and item_ambiguous == 0 and line_item_matches:
                    checks.append(
                        CheckResult(
                            "Authorized Service Matching",
                            "PASS",
                            f"All {len(line_item_matches)} invoiced service line(s) match authorized Work Order scope, quantities, and unit rates.",
                        )
                    )

            # Sum of invoice line amounts check
            line_amts = [li["line_amount"] for li in line_items if li["line_amount"] is not None]
            lines_sum = sum(line_amts, Decimal("0.00")) if line_amts else None

            if inv_subtotal is not None and inv_tax is not None:
                if not _within_tolerance(inv_subtotal + inv_tax, inv_total, fixed_tol, pct_tol):
                    financial_status = "ARITHMETIC_ERROR"
                    tax_status = "MISMATCH"
                    msg = (
                        f"Subtotal ({inv_subtotal:.2f}) + Tax ({inv_tax:.2f}) = "
                        f"{(inv_subtotal + inv_tax):.2f} does not match Total ({inv_total:.2f})."
                    )
                    hard_failures.append(msg)
                    flags.append("TAX_ARITHMETIC_MISMATCH")
                    checks.append(CheckResult("Tax & Arithmetic Check", "FAIL", msg))
                else:
                    tax_status = "PASS"
            elif inv_subtotal is not None and inv_tax is None:
                if not _within_tolerance(inv_subtotal, inv_total, fixed_tol, pct_tol):
                    financial_status = "ARITHMETIC_ERROR"
                    tax_status = "MISMATCH"
                    msg = f"Subtotal ({inv_subtotal:.2f}) differs from Total ({inv_total:.2f}) with no tax field."
                    hard_failures.append(msg)
                    flags.append("SUBTOTAL_TOTAL_MISMATCH")
                    checks.append(CheckResult("Tax & Arithmetic Check", "FAIL", msg))
                else:
                    tax_status = "PASS"
            elif lines_sum is not None and inv_tax is None:
                if not _within_tolerance(lines_sum, inv_total, fixed_tol, pct_tol):
                    financial_status = "ARITHMETIC_ERROR"
                    msg = f"Sum of line items ({lines_sum:.2f}) does not match Invoice Total ({inv_total:.2f})."
                    hard_failures.append(msg)
                    flags.append("LINES_TOTAL_MISMATCH")
                    checks.append(CheckResult("Financial Verification", "FAIL", msg))

            # Contract tax verification
            if contract is not None and inv_subtotal is not None and inv_tax is not None:
                expected_tax_rate = Decimal(str(contract.get("tax_rate_pct", "0.00"))) / Decimal("100")
                expected_tax = (inv_subtotal * expected_tax_rate).quantize(Decimal("0.01"))
                if not _within_tolerance(inv_tax, expected_tax, fixed_tol, pct_tol):
                    tax_status = "MISMATCH"
                    msg = (
                        f"Invoice tax ({inv_tax:.2f}) does not align with contract tax rate "
                        f"({contract.get('tax_rate_pct')}% -> expected {expected_tax:.2f})."
                    )
                    hard_failures.append(msg)
                    flags.append("UNSUPPORTED_TAX_TREATMENT")
                    checks.append(CheckResult("Contract Tax Verification", "FAIL", msg))

            # Currency & Work Order approved limit checks
            if work_order and wo_approved_amt is not None:
                if inv_currency != str(work_order["currency"]).upper():
                    financial_status = "CURRENCY_MISMATCH"
                    msg = f"Currency mismatch: invoice={inv_currency} vs WO={work_order['currency']}."
                    hard_failures.append(msg)
                    flags.append("CURRENCY_MISMATCH")
                    checks.append(CheckResult("Financial Verification", "FAIL", msg))
                else:
                    allowed_wo_max = wo_approved_amt + max(fixed_tol, wo_approved_amt * pct_tol)
                    if inv_total > allowed_wo_max:
                        financial_status = "OVERBILLED"
                        msg = (
                            f"Overbilling detected: invoice amount {inv_currency} {inv_total:.2f} "
                            f"exceeds approved WO amount {inv_currency} {wo_approved_amt:.2f}."
                        )
                        hard_failures.append(msg)
                        flags.append("OVERBILLED")
                        checks.append(CheckResult("Financial Verification", "FAIL", msg))
                    elif cum_after > allowed_wo_max:
                        financial_status = "OVERBILLED"
                        msg = (
                            f"Cumulative billing ({inv_currency} {cum_after:.2f}) exceeds "
                            f"approved WO limit ({inv_currency} {wo_approved_amt:.2f})."
                        )
                        hard_failures.append(msg)
                        flags.append("CUMULATIVE_OVERBILLING")
                        checks.append(CheckResult("Financial Verification", "FAIL", msg))
                    elif inv_total < wo_approved_amt - fixed_tol:
                        if financial_status == "PASS":
                            financial_status = "PARTIAL_BILLING"
                        flags.append("PARTIAL_OR_DISCOUNT_BILLING")
                        warnings.append(
                            f"Invoice amount ({inv_currency} {inv_total:.2f}) is lower than approved WO "
                            f"amount ({inv_currency} {wo_approved_amt:.2f}); verify partial billing or vendor discount."
                        )
                        checks.append(
                            CheckResult(
                                "Financial Verification",
                                "REVIEW",
                                f"Partial/discounted billing: {inv_total:.2f} vs approved {wo_approved_amt:.2f}.",
                            )
                        )
                    elif financial_status == "PASS":
                        checks.append(
                            CheckResult(
                                "Financial Verification",
                                "PASS",
                                f"Invoice total {inv_currency} {inv_total:.2f} matches authorized WO estimate {wo_approved_amt:.2f}.",
                            )
                        )

                    if inv_total > auto_max_amt:
                        flags.append("OVERSIZED_PAYMENT_ESCALATION")
                        warnings.append(
                            f"Invoice amount {inv_total:.2f} exceeds straight-through threshold {auto_max_amt:.2f}."
                        )

        # ------------------------------------------------------------------
        # 7. Contract & Rate Card Validation
        # ------------------------------------------------------------------
        contract_status = "NO_CONTRACT"
        if contract:
            contract_status = "PASS"
            c_status = str(contract.get("status", "")).upper()
            c_from = parse_date_obj(contract.get("valid_from"))
            c_to = parse_date_obj(contract.get("valid_to"))
            if c_status != "ACTIVE" or (inv_date_obj and ((c_from and inv_date_obj < c_from) or (c_to and inv_date_obj > c_to))):
                contract_status = "EXPIRED"
                msg = f"Contract {contract['contract_ref']} is inactive or out of validity period."
                hard_failures.append(msg)
                flags.append("CONTRACT_EXPIRED")
                checks.append(CheckResult("Contract Validation", "FAIL", msg))
            elif payment_terms_raw and payment_terms_raw.lower() != str(contract.get("payment_terms", "")).lower():
                contract_status = "TERMS_MISMATCH"
                msg = f"Payment terms '{payment_terms_raw}' differ from contract '{contract['payment_terms']}'."
                warnings.append(msg)
                flags.append("PAYMENT_TERMS_MISMATCH")
                checks.append(CheckResult("Contract Validation", "REVIEW", msg))

            rate_cards = contract.get("rate_cards") or []
            if rate_cards and line_items and cnt_cfg.get("enforce_rate_card", True):
                var_pct = Decimal(str(contract.get("permitted_variance_pct", cnt_cfg.get("default_permitted_variance_pct", "2.0")))) / Decimal("100")
                for idx, li in enumerate(line_items):
                    li_desc = li["description"]
                    li_rate = li["unit_rate"]
                    if not li_desc or li_rate is None:
                        continue
                    best_rc = max(
                        rate_cards,
                        key=lambda rc: fuzz.token_set_ratio(li_desc.lower(), str(rc["description"]).lower()),
                    )
                    sim = fuzz.token_set_ratio(li_desc.lower(), str(best_rc["description"]).lower())
                    if sim >= 65:
                        rc_price = Decimal(str(best_rc["unit_price"]))
                        max_allowed = rc_price * (Decimal("1") + var_pct)
                        if li_rate > max_allowed:
                            contract_status = "RATE_MISMATCH"
                            msg = (
                                f"Line {idx + 1} unit rate ({li_rate:.2f}) exceeds contract rate card "
                                f"'{best_rc['description']}' ({rc_price:.2f} + {var_pct * 100:.1f}%)."
                            )
                            hard_failures.append(msg)
                            flags.append("RATE_CARD_EXCEEDED")
                            checks.append(CheckResult("Rate Card Check", "FAIL", msg))

            if contract_status == "PASS":
                checks.append(
                    CheckResult(
                        "Contract Validation",
                        "PASS",
                        f"Contract {contract['contract_ref']} active; terms and rate card compliant.",
                    )
                )

        # ------------------------------------------------------------------
        # 8. Duplicate & Anomaly Checks
        # ------------------------------------------------------------------
        duplicate_status = "NONE"
        if duplicates.get("hash_matches"):
            duplicate_status = "HASH_DUPLICATE"
            prior = duplicates["hash_matches"][0]
            msg = f"Duplicate document hash detected (matches case {prior['case_id']} / file {prior['filename']})."
            hard_failures.append(msg)
            flags.append("DUPLICATE_DOCUMENT_HASH")
            checks.append(CheckResult("Duplicate Detection", "FAIL", msg))
        elif duplicates.get("vendor_invoice_matches") or duplicates.get("invoice_number_matches"):
            duplicate_status = "INVOICE_DUPLICATE"
            prior = (duplicates.get("vendor_invoice_matches") or duplicates.get("invoice_number_matches"))[0]
            msg = f"Duplicate invoice number '{inv_num}' already processed in case {prior['case_id']}."
            hard_failures.append(msg)
            flags.append("DUPLICATE_INVOICE_NUMBER")
            checks.append(CheckResult("Duplicate Detection", "FAIL", msg))
        elif duplicates.get("prior_wo_invoices"):
            duplicate_status = "REPEATED_WO_BILLING"
            prior_ids = [p["case_id"] for p in duplicates["prior_wo_invoices"]]
            msg = f"Work Order {wo_ref} already has prior non-rejected invoice(s): {', '.join(prior_ids)}."
            warnings.append(msg)
            flags.append("REPEATED_WO_BILLING")
            checks.append(CheckResult("Duplicate Detection", "REVIEW", msg))
        else:
            checks.append(CheckResult("Duplicate Detection", "PASS", "No duplicate document or invoice number found."))

        # ------------------------------------------------------------------
        # 9. Branch, Site & Field Ticket Verification
        # ------------------------------------------------------------------
        branch_status = "NOT_APPLICABLE"
        combined_notes_text = " ".join(
            t for t in [inv_notes_raw or "", doc_text] if t
        ).strip()

        if work_order:
            wo_branch = str(work_order.get("branch_name") or work_order.get("site_location") or "").strip()
            wo_ft = str(work_order.get("field_ticket_ref") or "").strip()
            inv_branch_candidates = " ".join(
                t
                for t in [
                    inv_branch_raw or "",
                    (_get_field(fields, "supplier_address"))[0] or "",
                    (_get_field(fields, "bill_to_address"))[0] or "",
                    doc_text,
                ]
                if t
            )

            branch_warn_match = BRANCH_WARNING_RE.search(combined_notes_text)
            if branch_warn_match:
                branch_status = "REVIEW"
                msg = (
                    f"Branch / field ticket warning in completion notes: '{branch_warn_match.group(0)}'. "
                    "Requires site verification before payment."
                )
                warnings.append(msg)
                flags.append("BRANCH_OR_TICKET_REVIEW")
                checks.append(CheckResult("Branch & Field Ticket Verification", "REVIEW", msg))
            elif wo_branch:
                norm_wo_branch = normalize_service_text(wo_branch)
                norm_inv_loc = normalize_service_text(inv_branch_candidates)
                if norm_inv_loc:
                    sim = fuzz.partial_ratio(norm_wo_branch, norm_inv_loc)
                    if sim >= 75:
                        branch_status = "PASS"
                        checks.append(
                            CheckResult(
                                "Branch & Field Ticket Verification",
                                "PASS",
                                f"Branch/site matches Work Order location '{wo_branch}'.",
                            )
                        )
                    else:
                        branch_status = "REVIEW"
                        msg = f"Invoice location does not clearly confirm WO branch '{wo_branch}'."
                        warnings.append(msg)
                        flags.append("BRANCH_OR_TICKET_REVIEW")
                        checks.append(CheckResult("Branch & Field Ticket Verification", "REVIEW", msg))
                else:
                    branch_status = "PASS"
            else:
                branch_status = "PASS"

            # Field ticket cross-check if both present
            if wo_ft and combined_notes_text:
                inv_fts = [m.group(1).upper() for m in FIELD_TICKET_RE.finditer(combined_notes_text)]
                if inv_fts and all(ft.replace("-", "") != wo_ft.upper().replace("-", "") for ft in inv_fts):
                    branch_status = "REVIEW"
                    msg = f"Invoice field ticket reference(s) {inv_fts} differ from Work Order ticket '{wo_ft}'."
                    warnings.append(msg)
                    flags.append("BRANCH_OR_TICKET_REVIEW")
                    checks.append(CheckResult("Branch & Field Ticket Verification", "REVIEW", msg))

        # ------------------------------------------------------------------
        # 10. Work Order Status & Completion Verification (Never a Vendor/Qty Error)
        # ------------------------------------------------------------------
        completion_status = "NOT_APPLICABLE"
        if work_order:
            wo_status = str(work_order["status"]).upper()
            has_comp_date = bool(work_order.get("completion_date"))
            wo_notes = (work_order.get("completion_notes") or "").strip()
            inv_has_comp = bool((inv_notes_raw or "").strip()) or bool(
                re.search(r"\b(completed|signed|field\s*ticket|completion\s*notes)\b", doc_text, re.I)
            )

            # Check operational requirements (e.g., verify operation, clean work area)
            wo_desc_lower = str(work_order.get("description") or "").lower()
            missing_ops: list[str] = []
            if "clean" in wo_desc_lower and "clean" not in combined_notes_text.lower() and wo_status != "COMPLETED":
                missing_ops.append("work area cleaning")
            if "verify" in wo_desc_lower and "verif" not in combined_notes_text.lower() and wo_status != "COMPLETED":
                missing_ops.append("operation verification")

            if wo_status == "COMPLETED" and (wo_notes or has_comp_date) and not missing_ops:
                completion_status = "COMPLETED"
                checks.append(
                    CheckResult(
                        "Completion Verification",
                        "PASS",
                        f"Work Order marked COMPLETED ({work_order.get('completion_date') or 'date recorded'}) with completion notes.",
                    )
                )
            elif wo_status in {"APPROVED", "IN_PROGRESS", "ACTIVE"} or not has_comp_date or missing_ops:
                completion_status = "REVIEW"
                reasons = []
                if wo_status in {"APPROVED", "IN_PROGRESS", "ACTIVE"}:
                    reasons.append(f"WO status is '{wo_status}' (authorized, not yet marked COMPLETED)")
                if not has_comp_date:
                    reasons.append("completion_date is not recorded")
                if not inv_has_comp and not wo_notes:
                    reasons.append("missing signed completion record")
                if missing_ops:
                    reasons.append("missing confirmation of " + ", ".join(missing_ops))
                msg = "Completion verification requires review: " + "; ".join(reasons) + "."
                warnings.append(msg)
                flags.append("COMPLETION_EVIDENCE_REVIEW")
                checks.append(CheckResult("Completion Verification", "REVIEW", msg))
            else:
                completion_status = "MISSING_EVIDENCE"
                msg = "Work Order is COMPLETED but lacks completion notes."
                warnings.append(msg)
                flags.append("MISSING_COMPLETION_NOTES")
                checks.append(CheckResult("Completion Verification", "REVIEW", msg))

        if recon_notes:
            warnings.extend(recon_notes)

        return ComparisonReport(
            completeness_status=completeness_status,
            wo_found=wo_found,
            wo_number=work_order["wo_number"] if work_order else wo_ref,
            wo_version_used=wo_version,
            vendor_match_status=vendor_match_status,
            vendor_similarity_score=vendor_similarity,
            customer_match_status=customer_match_status,
            customer_similarity_score=customer_similarity,
            date_status=date_status,
            financial_status=financial_status,
            tax_status=tax_status,
            contract_status=contract_status,
            duplicate_status=duplicate_status,
            authorized_service_status=authorized_service_status,
            completion_status=completion_status,
            branch_status=branch_status,
            bank_detail_change_detected=bank_change_detected,
            non_payable_marker_detected=non_payable,
            document_warnings=detected_warnings,
            invoice_amount=f"{inv_total:.2f}" if inv_total is not None else None,
            approved_amount=f"{wo_approved_amt:.2f}" if wo_approved_amt is not None else None,
            subtotal_amount=f"{inv_subtotal:.2f}" if inv_subtotal is not None else None,
            tax_amount=f"{inv_tax:.2f}" if inv_tax is not None else None,
            cumulative_billed_before=f"{cumulative_billed_before:.2f}",
            cumulative_billed_after=f"{cum_after:.2f}" if cum_after is not None else None,
            currency=inv_currency,
            line_item_matches=line_item_matches,
            hard_failures=hard_failures,
            warnings=warnings,
            flags=list(dict.fromkeys(flags)),
            checks=checks,
        )
