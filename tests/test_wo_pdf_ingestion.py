"""Tests ensuring no pre-seeded Work Orders exist and Work Order PDF ingestion works."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.dependencies import get_db, get_wo_ingestion
from src.api.main import app
from src.db.database import DatabaseManager
from src.db.repositories import WorkOrderRepository, seed_sample_data
from src.services.pipeline import VerificationPipeline
from src.services.wo_extractor import WorkOrderIngestionService, WorkOrderPDFExtractor
from tests.conftest import make_extraction


def test_seed_has_zero_work_orders(test_settings):
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)
    assert WorkOrderRepository(fresh_db).list_all() == []


def test_work_order_pdf_normalization_and_upload_api(test_settings):
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)

    def fake_wo_extractor(filename: str, _raw: bytes):
        return WorkOrderPDFExtractor.normalize_extracted_wo(
            {
                "wo_number": "WO-550011",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "description": "Vault lock overhaul",
                "issue_date": "10 Aug 2026",
                "completion_deadline": "25 Aug 2026",
                "completion_date": "12 Aug 2026",
                "status": "COMPLETED",
                "currency": "USD",
                "approved_amount": None,
                "completion_notes": "Signed off by branch lead.",
                "items": [
                    {
                        "description": "Vault lock overhaul",
                        "quantity": "2",
                        "unit": "unit",
                        "unit_price": "$150.00",
                    }
                ],
            },
            ocr_used=False,
        )

    app.dependency_overrides[get_db] = lambda: fresh_db
    app.dependency_overrides[get_wo_ingestion] = lambda: WorkOrderIngestionService(
        fresh_db, settings=test_settings, extractor_fn=fake_wo_extractor
    )
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/work-orders/upload-pdf",
            files=[("files", ("WO-550011.pdf", b"%PDF-1.4 fake", "application/pdf"))],
        )
        assert resp.status_code == 200
        body = resp.json()
        assert len(body) == 1
        assert body[0]["status"] == "CREATED_FROM_PDF"
        wo = body[0]["work_order"]
        assert wo["wo_number"] == "WO-550011"
        assert wo["approved_amount"] == "300.00"
        assert wo["issue_date"] == "2026-08-10"
        assert wo["version"] == 1

        # Re-uploading same WO PDF increments version to 2
        resp2 = client.post(
            "/api/v1/work-orders/upload-pdf",
            files=[("files", ("WO-550011_v2.pdf", b"%PDF-1.4 fake v2", "application/pdf"))],
        )
        assert resp2.status_code == 200
        assert resp2.json()[0]["status"] == "UPDATED_FROM_PDF"
        assert resp2.json()[0]["work_order"]["version"] == 2
    finally:
        app.dependency_overrides.clear()


def test_invoice_wo_lookup_across_db_and_missing_wo_message(test_settings, policy):
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)

    # Seed only one Work Order via WO ingestion
    WorkOrderRepository(fresh_db).create(
        {
            "wo_number": "WO-550011",
            "vendor_name": "Northstar Facilities LLC",
            "vendor_email": "billing@northstar-facilities.example.com",
            "description": "Vault lock overhaul",
            "issue_date": "2026-08-01",
            "start_date": "2026-08-05",
            "completion_deadline": "2026-08-25",
            "completion_date": "2026-08-12",
            "status": "COMPLETED",
            "currency": "USD",
            "approved_amount": "300.00",
            "completion_notes": "Signed off by branch lead.",
        },
        items=[{"description": "Vault lock overhaul", "quantity": "2", "unit": "unit", "unit_price": "150.00"}],
    )

    pipeline = VerificationPipeline(db=fresh_db, settings=test_settings, policy=policy)

    # Case 1: Invoice references a WO not present in DB -> specific invoice WO-not-found error
    ext_missing = make_extraction(
        invoice_number="INV-UNMATCHED-01",
        invoice_date="2026-08-12",
        wo_ref="WO-999888",
        total_amount="$300.00",
        subtotal="$300.00",
    )
    rec_missing = pipeline.process_extracted_json(ext_missing, "unmatched.pdf", "hash_unmatched_01")
    assert rec_missing["workflow_state"] == "HOLD"
    assert rec_missing["classification"] == "Work Order Mismatch"
    assert rec_missing["comparison_json"]["wo_found"] is False
    assert "WO_NOT_FOUND" in rec_missing["comparison_json"]["flags"]
    assert any("Work order not found for invoice INV-UNMATCHED-01" in f for f in rec_missing["comparison_json"]["hard_failures"])
    assert "Work order not found for invoice INV-UNMATCHED-01" in rec_missing["classification_rationale"]
    assert rec_missing["payment_amount_requested"] is None

    # Case 2: Invoice has minor spacing difference ("WO 550011") -> matches WO-550011 in DB
    ext_match = make_extraction(
        invoice_number="INV-MATCHED-02",
        invoice_date="2026-08-12",
        wo_ref="WO 550011",
        total_amount="$300.00",
        subtotal="$300.00",
        description="Vault lock overhaul",
        line_items=[{"description": "Vault lock overhaul", "quantity": "2", "unit_rate": "$150.00", "line_amount": "$300.00", "confidence": 0.96}],
    )
    rec_match = pipeline.process_extracted_json(ext_match, "matched.pdf", "hash_matched_02")
    assert rec_match["comparison_json"]["wo_found"] is True
    assert rec_match["wo_number"] == "WO-550011"
    assert rec_match["workflow_state"] == "AUTO_APPROVE"


def test_upload_invoice_before_wo_then_upload_wo_updates_same_record_no_duplicate(test_settings, policy):
    fresh_db = DatabaseManager(test_settings.database_path)
    seed_sample_data(fresh_db)
    pipeline = VerificationPipeline(db=fresh_db, settings=test_settings, policy=policy)

    # Step 1: Upload invoice BEFORE Work Order -> WO_NOT_FOUND
    ext = make_extraction(
        invoice_number="INV-LATE-WO-1",
        invoice_date="2026-08-12",
        wo_ref="WO-777001",
        total_amount="$300.00",
        subtotal="$300.00",
        description="Vault lock overhaul",
        line_items=[{"description": "Vault lock overhaul", "quantity": "2", "unit_rate": "$150.00", "line_amount": "$300.00", "confidence": 0.96}],
    )
    r1 = pipeline.process_extracted_json(ext, "late_wo.pdf", "hash_late_wo_1")
    assert r1["case_id"] == "INV-LATE-WO-1"
    assert r1["workflow_state"] == "HOLD"
    assert "WO_NOT_FOUND" in r1["comparison_json"]["flags"]

    # Step 2: Upload matching Work Order PDF -> automatically re-verifies waiting invoice in place!
    def fake_wo_ext(_fname: str, _raw: bytes):
        return WorkOrderPDFExtractor.normalize_extracted_wo(
            {
                "wo_number": "WO-777001",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "description": "Vault lock overhaul",
                "issue_date": "2026-08-01",
                "completion_deadline": "2026-08-25",
                "completion_date": "2026-08-12",
                "status": "COMPLETED",
                "currency": "USD",
                "approved_amount": "300.00",
                "completion_notes": "Signed off.",
                "items": [{"description": "Vault lock overhaul", "quantity": "2", "unit": "unit", "unit_price": "150.00"}],
            }
        )

    wo_svc = WorkOrderIngestionService(fresh_db, settings=test_settings, extractor_fn=fake_wo_ext)
    ingest_res = wo_svc.ingest_files([("WO-777001.pdf", b"%PDF-wo")])
    assert ingest_res[0]["reverified_cases"] == ["INV-LATE-WO-1"]

    # Step 3: Re-uploading same invoice PDF does NOT create duplicate or increase count
    r2 = pipeline.process_extracted_json(ext, "late_wo.pdf", "hash_late_wo_1")
    assert r2["case_id"] == "INV-LATE-WO-1"
    assert r2["workflow_state"] == "AUTO_APPROVE"
    assert r2["payment_request_json"]["sap_payment_generated"] is True
    assert len(pipeline.invoice_repo.list_records()) == 1
