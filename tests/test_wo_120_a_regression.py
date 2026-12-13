"""Regression and unit tests for WO-120-A / INV-88920 and all fixed validation rules."""

from __future__ import annotations

from src.db.database import DatabaseManager
from src.db.repositories import WorkOrderRepository, seed_sample_data
from src.services.comparison import compare_company_names, normalize_company_name
from src.services.pipeline import VerificationPipeline
from src.services.wo_extractor import WorkOrderPDFExtractor
from tests.conftest import make_extraction


def test_company_name_normalization_and_role_matching():
    assert normalize_company_name("XYZ CORP") == "xyz"
    assert normalize_company_name("XYZ Corporation.") == "xyz"
    assert compare_company_names("XYZ CORP", "XYZ Corp") == 100.0
    assert compare_company_names("Northstar Facilities LLC", "Northstar Facilities, Ltd.") == 100.0
    assert compare_company_names("XYZ CORP", "ABC Corp") < 75.0


def test_wo_extraction_fixes_role_swap_and_mangled_items():
    wo_text = (
        "WORK ORDER | WO-120-A\n"
        "Requested by: ABC Corp | Assigned vendor: XYZ Corp\n"
        "Branch: North Park Branch - Vault | Field ticket: FT-120-A\n"
        "Service item | Qty | Unit rate | Amount\n"
        "SD box maintenance | 6 | $50.00 | $300.00\n"
        "Dual-custody lock replacement | 1 | $120.00 | $120.00\n"
        "Authorized estimate | $420.00\n"
        "SYNTHETIC TEST DOCUMENT | Not payable | Page 1 of 1"
    )
    # Simulate an LLM response that accidentally swapped vendor_name & leaked header/total rows
    normalized = WorkOrderPDFExtractor.normalize_extracted_wo(
        {
            "wo_number": "WO-120-A",
            "vendor_name": "ABC Corp",
            "customer_name": "ABC Corp",
            "description": "Maintain 6 sd boxes and replace 1 dual-custody locks. Verify operation and clean the work area.",
            "status": "APPROVED",
            "currency": "USD",
            "approved_amount": "420.00",
            "items": [
                {"description": "Service item", "quantity": "1", "unit_price": "50.00", "line_amount": "300.00"},
                {"description": "Authorized estimate", "quantity": "1", "unit_price": "420.00", "line_amount": "420.00"},
            ],
        },
        source_text=wo_text,
    )
    wo_data = normalized["wo_data"]
    items = normalized["items"]

    assert wo_data["vendor_name"] == "XYZ Corp"
    assert wo_data["customer_name"] == "ABC Corp"
    assert wo_data["branch_name"] == "North Park Branch - Vault"
    assert wo_data["field_ticket_ref"] == "FT-120-A"
    assert "SYNTHETIC" in (wo_data["document_warning"] or "")
    assert len(items) == 2
    assert items[0]["description"] == "SD box maintenance"
    assert items[0]["quantity"] == "6"
    assert items[1]["description"] == "Dual-custody lock replacement"
    assert items[1]["quantity"] == "1"


def test_wo_120_a_and_inv_88920_exact_regression(test_settings, policy):
    """
    Regression test matching WO-120-A and WO-120-A_invoice (INV-88920):
    - Vendor, Customer, WO#, Quantities, Unit rates, Financial Total, Scope: PASS
    - Completion verification: REVIEW
    - Branch / Field ticket warning: REVIEW
    - Synthetic document warning: FLAG
    - Final workflow state: HOLD (NOT vendor mismatch, NOT quantity exceeded!)
    """
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)

    WorkOrderRepository(fresh_db).create(
        {
            "wo_number": "WO-120-A",
            "vendor_name": "XYZ Corp",
            "customer_name": "ABC Corp",
            "branch_name": "North Park Branch - Vault",
            "site_location": "North Park Branch - Vault",
            "field_ticket_ref": "FT-120-A",
            "authorized_scope": "SD box maintenance; Dual-custody lock replacement",
            "document_warning": "SYNTHETIC TEST DOCUMENT | Not payable | Page 1 of 1",
            "description": "Maintain 6 sd boxes and replace 1 dual-custody locks. Verify operation and clean the work area.",
            "issue_date": "2026-11-01",
            "start_date": "2026-11-05",
            "completion_deadline": "2026-11-30",
            "completion_date": None,
            "status": "APPROVED",
            "currency": "USD",
            "approved_amount": "420.00",
            "completion_notes": "Field ticket: FT-120-A.",
        },
        items=[
            {"description": "SD box maintenance", "quantity": "6", "unit": "unit", "unit_price": "50.00", "line_amount": "300.00"},
            {"description": "Dual-custody lock replacement", "quantity": "1", "unit": "unit", "unit_price": "120.00", "line_amount": "120.00"},
        ],
    )

    pipeline = VerificationPipeline(db=fresh_db, settings=test_settings, policy=policy)

    # Test with OCR-like extraction (where lock row was misread into tax_amount + branch warning in doc_text)
    inv_extraction = {
        "document_type": "invoice",
        "document_text": (
            "XYZ CORP | INV-88920\n"
            "Work order reference: WO-120-A\n"
            "Bill to: ABC Corp | Branch: North Park Branch - Vault\n"
            "COMPLETION NOTES\n"
            "Field ticket FT-120-A. Technician notes indicate the signed field ticket may belong to another branch.\n"
            "SD box maintenance | 6 | $50.00 | $300.00\n"
            "Dual-custody lock replacement | 1 | $120.00 | $120.00\n"
            "Total | $420.00\n"
            "SYNTHETIC TEST DOCUMENT | Not payable | Page 1 of 1"
        ),
        "fields": {
            "invoice_number": {"value": "INV-88920", "confidence": 0.89},
            "invoice_date": {"value": "Nov 20, 2026", "confidence": 0.89},
            "supplier_name": {"value": "XYZ CORP", "confidence": 0.89},
            "bill_to_name": {"value": "ABC Corp", "confidence": 0.89},
            "work_order_reference": {"value": "WO-120-A", "confidence": 0.89},
            "service_location": {"value": "North Park Branch - Vault", "confidence": 0.89},
            "currency": {"value": "USD", "confidence": 0.89},
            "subtotal": {"value": "$300.00", "confidence": 0.89},
            "tax_amount": {"value": "$120.00", "confidence": 0.89, "evidence": "1 | $120.00 | $120.00"},
            "total_amount": {"value": "$420.00", "confidence": 0.89},
            "document_warning": {"value": "SYNTHETIC TEST DOCUMENT | Not payable | Page 1 of 1", "confidence": 0.89},
        },
        "line_items": [
            {"description": "SD box maintenance", "quantity": "6", "unit_rate": "$50.00", "line_amount": "$300.00", "confidence": 0.88}
        ],
        "extraction_confidence": {"score": 0.88, "needs_review": False, "issues": []},
    }

    rec = pipeline.process_extracted_json(inv_extraction, "WO-120-A_invoice.pdf", "hash_inv_88920")
    comp = rec["comparison_json"]

    assert comp["vendor_match_status"] == "MATCH"
    assert comp["customer_match_status"] == "MATCH"
    assert comp["financial_status"] == "PASS"
    assert comp["authorized_service_status"] == "PASS"
    assert comp["completion_status"] == "REVIEW"
    assert comp["branch_status"] == "REVIEW"
    assert comp["non_payable_marker_detected"] is True
    assert comp["hard_failures"] == []
    assert "QUANTITY_EXCEEDS_WO" not in comp["flags"]
    assert "VENDOR_MISMATCH" not in comp["flags"]
    assert "BRANCH_OR_TICKET_REVIEW" in comp["flags"]
    assert "COMPLETION_EVIDENCE_REVIEW" in comp["flags"]
    assert "NON_PAYABLE_MARKER" in comp["flags"]
    assert rec["workflow_state"] == "HOLD"
    assert rec["payment_request_json"]["sap_payment_generated"] is False


def test_clean_completed_work_order_approves_not_stuck_on_hold(test_settings, policy):
    """Ensure valid completed work with matching branch, ticket, vendor, customer, and no markers approves."""
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)

    WorkOrderRepository(fresh_db).create(
        {
            "wo_number": "WO-200-B",
            "vendor_name": "Apex Mechanical LLC",
            "customer_name": "Metro Bank Corp",
            "branch_name": "Downtown Main",
            "field_ticket_ref": "FT-200-B",
            "authorized_scope": "SD box maintenance; Dual-custody lock replacement",
            "description": "Maintain 6 sd boxes and replace 1 dual-custody lock. Verify operation and clean the work area.",
            "issue_date": "2026-10-01",
            "start_date": "2026-10-02",
            "completion_deadline": "2026-10-30",
            "completion_date": "2026-10-15",
            "status": "COMPLETED",
            "currency": "USD",
            "approved_amount": "420.00",
            "completion_notes": "Completed FT-200-B at Downtown Main; verified operation and cleaned work area.",
        },
        items=[
            {"description": "SD box maintenance", "quantity": "6", "unit": "unit", "unit_price": "50.00", "line_amount": "300.00"},
            {"description": "Dual-custody lock replacement", "quantity": "1", "unit": "unit", "unit_price": "120.00", "line_amount": "120.00"},
        ],
    )

    pipeline = VerificationPipeline(db=fresh_db, settings=test_settings, policy=policy)
    ext = make_extraction(
        invoice_number="INV-CLEAN-200",
        invoice_date="2026-10-16",
        supplier_name="APEX MECHANICAL CORPORATION" if False else "Apex Mechanical, LLC.",
        wo_ref="WO-200-B",
        total_amount="$420.00",
        subtotal="$420.00",
        description="SD box maintenance",
        line_items=[
            {"description": "SD box maintenance", "quantity": "6", "unit_rate": "$50.00", "line_amount": "$300.00", "confidence": 0.96},
            {"description": "Dual-custody lock replacement", "quantity": "1", "unit_rate": "$120.00", "line_amount": "$120.00", "confidence": 0.96},
        ],
        extra_fields={
            "bill_to_name": {"value": "Metro Bank", "confidence": 0.96},
            "service_location": {"value": "Downtown Main", "confidence": 0.96},
            "notes": {"value": "Verified operation, cleaned work area, signed FT-200-B.", "confidence": 0.96},
        },
    )
    rec = pipeline.process_extracted_json(ext, "clean_200.pdf", "hash_clean_200")
    assert rec["workflow_state"] == "AUTO_APPROVE"
    assert rec["classification"] == "Straight-Through Payable"
    assert rec["payment_request_json"]["sap_payment_generated"] is True


def test_item_level_quantity_excess_duplicate_lines_and_unauthorized_service(test_settings, policy):
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)

    WorkOrderRepository(fresh_db).create(
        {
            "wo_number": "WO-300-C",
            "vendor_name": "XYZ Corp",
            "customer_name": "ABC Corp",
            "description": "SD box maintenance and lock replacement",
            "issue_date": "2026-10-01",
            "start_date": "2026-10-01",
            "completion_deadline": "2026-10-30",
            "completion_date": "2026-10-10",
            "status": "COMPLETED",
            "currency": "USD",
            "approved_amount": "420.00",
            "completion_notes": "Signed completion.",
        },
        items=[
            {"description": "SD box maintenance", "quantity": "6", "unit": "unit", "unit_price": "50.00", "line_amount": "300.00"},
            {"description": "Dual-custody lock replacement", "quantity": "1", "unit": "unit", "unit_price": "120.00", "line_amount": "120.00"},
        ],
    )
    pipeline = VerificationPipeline(db=fresh_db, settings=test_settings, policy=policy)

    # Duplicate SD box lines adding up to 7 (> 6 authorized) -> REJECT
    ext_qty = make_extraction(
        invoice_number="INV-QTY-DUP",
        invoice_date="2026-10-11",
        supplier_name="XYZ Corp",
        wo_ref="WO-300-C",
        total_amount="$350.00",
        subtotal="$350.00",
        line_items=[
            {"description": "SD box maintenance", "quantity": "4", "unit_rate": "$50.00", "line_amount": "$200.00", "confidence": 0.96},
            {"description": "SD box maintenance", "quantity": "3", "unit_rate": "$50.00", "line_amount": "$150.00", "confidence": 0.96},
        ],
    )
    r_qty = pipeline.process_extracted_json(ext_qty, "qty_dup.pdf", "hash_qty_dup")
    assert r_qty["workflow_state"] == "REJECT"
    assert "QUANTITY_EXCEEDS_WO" in r_qty["comparison_json"]["flags"]

    # Unrelated / unauthorized service -> REJECT
    ext_unauth = make_extraction(
        invoice_number="INV-UNAUTH",
        invoice_date="2026-10-11",
        supplier_name="XYZ Corp",
        wo_ref="WO-300-C",
        total_amount="$200.00",
        subtotal="$200.00",
        line_items=[
            {"description": "Roof waterproofing and parking lot paving", "quantity": "1", "unit_rate": "$200.00", "line_amount": "$200.00", "confidence": 0.96},
        ],
    )
    r_unauth = pipeline.process_extracted_json(ext_unauth, "unauth.pdf", "hash_unauth")
    assert r_unauth["workflow_state"] == "REJECT"
    assert "UNAUTHORIZED_SERVICE" in r_unauth["comparison_json"]["flags"]
