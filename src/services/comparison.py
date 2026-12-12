"""Deterministic Python business verification engine (Decimal-safe)."""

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


def redact_sensitive_text(text: str | None) -> str:
    """Mask card/SSN-like sequences before storing or displaying audit logs."""
    if not text:
        return ""
    return SENSITIVE_RE.sub("[REDACTED]", text)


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


@dataclass
class CheckResult:
    name: str
    status: str  # PASS | REVIEW | FAIL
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
    date_status: str  # PASS | RETROSPECTIVE | EXPIRED | OUT_OF_WINDOW | INVALID
    financial_status: str  # PASS | PARTIAL_BILLING | OVERBILLED | CURRENCY_MISMATCH | ARITHMETIC_ERROR | MISSING
    tax_status: str  # PASS | MISMATCH | NOT_APPLICABLE
    contract_status: str  # PASS | RATE_MISMATCH | TERMS_MISMATCH | EXPIRED | NO_CONTRACT
    duplicate_status: str  # NONE | HASH_DUPLICATE | INVOICE_DUPLICATE | REPEATED_WO_BILLING
    completion_status: str  # COMPLETED | PENDING | MISSING_EVIDENCE | NOT_APPLICABLE
    bank_detail_change_detected: bool
    non_payable_marker_detected: bool
    invoice_amount: str | None
    approved_amount: str | None
    subtotal_amount: str | None
    tax_amount: str | None
    cumulative_billed_before: str
    cumulative_billed_after: str | None
    currency: str | None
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
        line_items = extraction.get("line_items") or []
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
        supplier_name, sup_conf = _get_field(fields, "supplier_name", "vendor_name", "seller_name")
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
        subtotal_raw, _ = _get_field(fields, "subtotal")
        tax_raw, _ = _get_field(fields, "tax_amount")
        service_date_raw, _ = _get_field(fields, "service_date")
        payment_terms_raw, _ = _get_field(fields, "payment_terms")
        doc_warning_raw, _ = _get_field(fields, "document_warning")

        inv_total = _to_decimal(total_raw)
        inv_subtotal = _to_decimal(subtotal_raw)
        inv_tax = _to_decimal(tax_raw)
        inv_currency = (inv_currency or (work_order["currency"] if work_order else "USD")).upper()

        # ------------------------------------------------------------------
        # 1. Completeness & Extraction Quality Check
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

        non_payable = bool(doc_warning_raw) or any(
            "NOT FOR PAYMENT" in iss.upper() or "VOID" in iss.upper() or "DRAFT" in iss.upper()
            for iss in ext_issues
        )
        if non_payable:
            flags.append("NON_PAYABLE_MARKER")
            if cnt_cfg.get("treat_non_payable_marker_as_review", True):
                warnings.append(
                    f"Document contains warning marker ({doc_warning_raw or 'NOT FOR PAYMENT / DRAFT'})."
                )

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
        elif ext_score < min_ext_conf or ext_needs_review or total_conf < 0.6 or inv_num_conf < 0.6:
            completeness_status = "REVIEW"
            msg = (
                f"Extraction requires review (score={ext_score:.2f}, "
                f"needs_review={ext_needs_review}, issues={len(ext_issues)})."
            )
            warnings.append(msg)
            flags.append("LOW_EXTRACTION_CONFIDENCE")
            checks.append(CheckResult("Completeness Validation", "REVIEW", msg, {"score": ext_score}))
        else:
            completeness_status = "PASS"
            checks.append(
                CheckResult("Completeness Validation", "PASS", f"All mandatory fields extracted (score={ext_score:.2f}).")
            )

        # ------------------------------------------------------------------
        # 2. Work Order Verification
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
            if wo_status in {"CANCELLED", "CLOSED", "REJECTED"}:
                msg = f"Work Order {work_order['wo_number']} is {wo_status} and cannot be billed."
                hard_failures.append(msg)
                flags.append(f"WO_{wo_status}")
                checks.append(CheckResult("Work Order Verification", "FAIL", msg))
            elif wo_status == "EXPIRED":
                msg = f"Work Order {work_order['wo_number']} is EXPIRED."
                hard_failures.append(msg)
                flags.append("WO_EXPIRED")
                checks.append(CheckResult("Work Order Verification", "FAIL", msg))
            elif wo_status not in {"APPROVED", "ACTIVE", "COMPLETED"}:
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
        # 3. Vendor Verification
        # ------------------------------------------------------------------
        vendor_match_status = "MISSING"
        vendor_similarity = 0.0
        auto_thresh = float(ver_cfg.get("vendor_auto_approve_score", self.settings.vendor_auto_approve_threshold))
        rev_thresh = float(ver_cfg.get("vendor_review_score", self.settings.vendor_fuzzy_match_threshold))

        if supplier_name and work_order:
            wo_vendor = str(work_order["vendor_name"]).strip()
            vendor_similarity = round(
                float(fuzz.token_sort_ratio(supplier_name.lower(), wo_vendor.lower())), 2
            )
            if vendor_similarity >= auto_thresh and sup_conf >= 0.70:
                vendor_match_status = "MATCH"
                checks.append(
                    CheckResult(
                        "Vendor Verification",
                        "PASS",
                        f"Invoice supplier '{supplier_name}' matches WO vendor '{wo_vendor}' ({vendor_similarity}%).",
                    )
                )
            elif vendor_similarity >= rev_thresh:
                vendor_match_status = "UNCERTAIN"
                msg = (
                    f"Minor/uncertain vendor match: invoice='{supplier_name}' vs "
                    f"WO='{wo_vendor}' ({vendor_similarity}% similarity)."
                )
                warnings.append(msg)
                flags.append("VENDOR_UNCERTAIN")
                checks.append(CheckResult("Vendor Verification", "REVIEW", msg))
            else:
                vendor_match_status = "MISMATCH"
                msg = (
                    f"Vendor mismatch: invoice supplier '{supplier_name}' does not match "
                    f"authorized WO vendor '{wo_vendor}' ({vendor_similarity}% similarity)."
                )
                hard_failures.append(msg)
                flags.append("VENDOR_MISMATCH")
                checks.append(CheckResult("Vendor Verification", "FAIL", msg))
        elif not supplier_name:
            vendor_match_status = "MISSING"
            checks.append(CheckResult("Vendor Verification", "FAIL", "Supplier name missing on invoice."))

        if supplier and str(supplier.get("status", "")).upper() != "ACTIVE":
            msg = f"Supplier {supplier['supplier_id']} is not ACTIVE ({supplier.get('status')})."
            hard_failures.append(msg)
            flags.append("SUPPLIER_INACTIVE")

        # ------------------------------------------------------------------
        # 4. Date & Retrospective Work Order Verification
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
                msg = (
                    f"Service date {svc_date_obj.isoformat()} is prior to Work Order "
                    f"start date {start_d.isoformat()}."
                )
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
        # 5. Financial & Arithmetic Verification (Decimal only)
        # ------------------------------------------------------------------
        financial_status = "PASS"
        tax_status = "NOT_APPLICABLE"
        cum_after: Decimal | None = None

        if inv_total is None:
            financial_status = "MISSING"
            checks.append(CheckResult("Financial Verification", "FAIL", "Invoice total amount is missing or unparseable."))
        else:
            cum_after = cumulative_billed_before + inv_total

            # Arithmetic consistency check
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

            # Contract tax rate verification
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

            # Currency & Work Order financial limit checks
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
                                f"Invoice total {inv_currency} {inv_total:.2f} matches WO limit {wo_approved_amt:.2f}.",
                            )
                        )

                    if inv_total > auto_max_amt:
                        flags.append("OVERSIZED_PAYMENT_ESCALATION")
                        warnings.append(
                            f"Invoice amount {inv_total:.2f} exceeds straight-through threshold {auto_max_amt:.2f}."
                        )

        # Line-item comparison against WO items
        if work_order and work_order.get("items") and line_items:
            wo_items = work_order["items"]
            wo_total_qty = sum(Decimal(str(it["quantity"])) for it in wo_items)
            inv_total_qty = Decimal("0")
            qty_found = False
            for li in line_items:
                q_val = _to_decimal(li.get("quantity") or li.get("qty"))
                if q_val is not None:
                    inv_total_qty += q_val
                    qty_found = True
            if qty_found and inv_total_qty > wo_total_qty:
                msg = f"Invoiced quantity ({inv_total_qty}) exceeds Work Order authorized quantity ({wo_total_qty})."
                hard_failures.append(msg)
                flags.append("QUANTITY_EXCEEDS_WO")
                checks.append(CheckResult("Line Item Quantity Check", "FAIL", msg))

        # ------------------------------------------------------------------
        # 6. Contract & Rate Card Validation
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

            # Rate card unit-rate check
            rate_cards = contract.get("rate_cards") or []
            if rate_cards and line_items and cnt_cfg.get("enforce_rate_card", True):
                var_pct = Decimal(str(contract.get("permitted_variance_pct", cnt_cfg.get("default_permitted_variance_pct", "2.0")))) / Decimal("100")
                for idx, li in enumerate(line_items):
                    li_desc = str(li.get("description") or "").strip()
                    li_rate = _to_decimal(li.get("unit_rate") or li.get("unit_price") or li.get("rate"))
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
        # 7. Duplicate & Anomaly Checks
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
        # 8. Completion Verification
        # ------------------------------------------------------------------
        completion_status = "NOT_APPLICABLE"
        if work_order:
            wo_status = str(work_order["status"]).upper()
            has_completion_date = bool(work_order.get("completion_date"))
            has_completion_notes = bool((work_order.get("completion_notes") or "").strip())
            if wo_status == "COMPLETED" and has_completion_notes:
                completion_status = "COMPLETED"
                checks.append(
                    CheckResult(
                        "Completion Verification",
                        "PASS",
                        f"Work Order marked COMPLETED ({work_order.get('completion_date') or 'date recorded'}) with completion notes.",
                    )
                )
            elif wo_status == "COMPLETED" and not has_completion_notes:
                completion_status = "MISSING_EVIDENCE"
                msg = "Work Order is COMPLETED but lacks completion notes."
                warnings.append(msg)
                flags.append("MISSING_COMPLETION_NOTES")
                checks.append(CheckResult("Completion Verification", "REVIEW", msg))
            else:
                completion_status = "PENDING"
                msg = (
                    f"Work Order {work_order['wo_number']} status is '{wo_status}' "
                    f"(completion_date={work_order.get('completion_date') or 'None'}); work not confirmed completed."
                )
                if date_cfg.get("require_wo_completion_status", True):
                    hard_failures.append(msg)
                    checks.append(CheckResult("Completion Verification", "FAIL", msg))
                else:
                    warnings.append(msg)
                    checks.append(CheckResult("Completion Verification", "REVIEW", msg))
                flags.append("PENDING_COMPLETION")

        return ComparisonReport(
            completeness_status=completeness_status,
            wo_found=wo_found,
            wo_number=work_order["wo_number"] if work_order else wo_ref,
            wo_version_used=wo_version,
            vendor_match_status=vendor_match_status,
            vendor_similarity_score=vendor_similarity,
            date_status=date_status,
            financial_status=financial_status,
            tax_status=tax_status,
            contract_status=contract_status,
            duplicate_status=duplicate_status,
            completion_status=completion_status,
            bank_detail_change_detected=bank_change_detected,
            non_payable_marker_detected=non_payable,
            invoice_amount=f"{inv_total:.2f}" if inv_total is not None else None,
            approved_amount=f"{wo_approved_amt:.2f}" if wo_approved_amt is not None else None,
            subtotal_amount=f"{inv_subtotal:.2f}" if inv_subtotal is not None else None,
            tax_amount=f"{inv_tax:.2f}" if inv_tax is not None else None,
            cumulative_billed_before=f"{cumulative_billed_before:.2f}",
            cumulative_billed_after=f"{cum_after:.2f}" if cum_after is not None else None,
            currency=inv_currency,
            hard_failures=hard_failures,
            warnings=warnings,
            flags=list(dict.fromkeys(flags)),
            checks=checks,
        )
