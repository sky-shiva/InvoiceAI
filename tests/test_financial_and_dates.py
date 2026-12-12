"""Unit tests for deterministic Decimal financial, vendor, status, and date checks."""

from __future__ import annotations

from decimal import Decimal

from src.services.pipeline import VerificationPipeline
from tests.conftest import make_extraction


def test_overbilling_600_wo_vs_80000_invoice_never_approved(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    # WO-800080 has approved_amount = 600.00
    ext = make_extraction(
        invoice_number="INV-OVER-80K",
        invoice_date="2026-09-19",
        supplier_name="Apex HVAC & Mechanical Inc",
        wo_ref="WO-800080",
        total_amount="$80,000.00",
        subtotal="$80,000.00",
        description="Quarterly chiller inspection",
        line_items=[
            {
                "description": "Quarterly chiller inspection",
                "quantity": "1",
                "unit_rate": "$80,000.00",
                "line_amount": "$80,000.00",
                "confidence": 0.96,
            }
        ],
    )
    rec = pipeline.process_extracted_json(ext, "overbill.pdf", "hash_over_80k")
    assert rec["workflow_state"] == "HOLD"
    assert rec["classification"] == "Financial / Overbilling Discrepancy"
    assert "OVERBILLED" in rec["comparison_json"]["flags"]


def test_cumulative_billing_exceeds_wo_limit(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    ext1 = make_extraction(
        invoice_number="INV-CUM-1",
        invoice_date="2026-08-12",
        wo_ref="WO-800074",
        total_amount="$300.00",
        subtotal="$300.00",
        line_items=[{"description": "Safe-deposit lock maintenance", "quantity": "3", "unit_rate": "$100.00", "line_amount": "$300.00", "confidence": 0.95}],
    )
    ext2 = make_extraction(
        invoice_number="INV-CUM-2",
        invoice_date="2026-08-13",
        wo_ref="WO-800074",
        total_amount="$200.00",
        subtotal="$200.00",
        line_items=[{"description": "Safe-deposit lock maintenance", "quantity": "2", "unit_rate": "$100.00", "line_amount": "$200.00", "confidence": 0.95}],
    )
    r1 = pipeline.process_extracted_json(ext1, "cum1.pdf", "hash_cum_1")
    r2 = pipeline.process_extracted_json(ext2, "cum2.pdf", "hash_cum_2")

    assert r1["workflow_state"] in {"NEEDS_REVIEW", "AUTO_APPROVE"}
    assert r2["workflow_state"] == "HOLD"
    assert "CUMULATIVE_OVERBILLING" in r2["comparison_json"]["flags"]


def test_currency_and_tax_arithmetic_mismatch(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    ext_cur = make_extraction(
        invoice_number="INV-EUR-1",
        currency="EUR",
        wo_ref="WO-800074",
    )
    rec_cur = pipeline.process_extracted_json(ext_cur, "eur.pdf", "hash_eur_1")
    assert rec_cur["workflow_state"] == "HOLD"
    assert rec_cur["classification"] == "Financial / Overbilling Discrepancy"

    ext_tax = make_extraction(
        invoice_number="INV-TAX-1",
        wo_ref="WO-800075",
        subtotal="$90.00",
        tax_amount="$360.00",
        total_amount="$360.00",
    )
    rec_tax = pipeline.process_extracted_json(ext_tax, "tax.pdf", "hash_tax_1")
    assert rec_tax["workflow_state"] in {"HOLD", "NEEDS_REVIEW"}
    assert rec_tax["classification"] == "Tax Mismatch"


def test_retrospective_work_order_flagged_for_review(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    # WO-800074 issue_date = 2026-08-01; invoice dated 2026-07-15
    ext = make_extraction(
        invoice_number="INV-RETRO-1",
        invoice_date="2026-07-15",
        wo_ref="WO-800074",
    )
    rec = pipeline.process_extracted_json(ext, "retro.pdf", "hash_retro_1")
    assert rec["workflow_state"] != "AUTO_APPROVE"
    assert rec["comparison_json"]["date_status"] == "RETROSPECTIVE"
    assert "RETROSPECTIVE_WORK_ORDER" in rec["comparison_json"]["flags"]


def test_cancelled_and_expired_and_pending_wo(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    # Cancelled WO-800082
    r_cancel = pipeline.process_extracted_json(
        make_extraction(invoice_number="INV-CANC", wo_ref="WO-800082", total_amount="$250.00", subtotal="$250.00"),
        "cancel.pdf",
        "hash_canc",
    )
    assert r_cancel["workflow_state"] == "HOLD"
    assert r_cancel["classification"] == "Work Order Mismatch"

    # Expired WO-800083
    r_exp = pipeline.process_extracted_json(
        make_extraction(
            invoice_number="INV-EXP",
            invoice_date="2025-01-15",
            supplier_name="Apex HVAC & Mechanical Inc",
            wo_ref="WO-800083",
            total_amount="$300.00",
            subtotal="$300.00",
        ),
        "exp.pdf",
        "hash_exp",
    )
    assert r_exp["workflow_state"] == "HOLD"
    assert r_exp["classification"] == "Work Order Mismatch"

    # Pending completion WO-800081 (status=ACTIVE, completion_date=None)
    r_pend = pipeline.process_extracted_json(
        make_extraction(
            invoice_number="INV-PEND",
            invoice_date="2026-10-10",
            supplier_name="Summit Security Systems Corp",
            wo_ref="WO-800081",
            total_amount="$450.00",
            subtotal="$450.00",
            description="Branch badge reader calibration",
            line_items=[{"description": "Branch badge reader calibration", "quantity": "3", "unit_rate": "$150.00", "line_amount": "$450.00", "confidence": 0.96}],
        ),
        "pend.pdf",
        "hash_pend",
    )
    assert r_pend["workflow_state"] == "HOLD"
    assert r_pend["classification"] == "Pending Completion"


def test_missing_fields_and_malformed_amount(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    ext = make_extraction(
        invoice_number=None,
        total_amount="NOT_A_NUMBER",
        subtotal=None,
        wo_ref="WO-800074",
    )
    rec = pipeline.process_extracted_json(ext, "malformed.pdf", "hash_malformed")
    assert rec["workflow_state"] == "NEEDS_REVIEW"
    assert rec["classification"] == "Missing Information"
    assert rec["invoice_amount"] is None
