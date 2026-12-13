"""Unit and API tests for email safety, Work Order versioning, and FastAPI endpoints."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api.dependencies import get_db, get_pipeline
from src.api.main import app
from src.db.repositories import (
    AuditRepository,
    EmailLogRepository,
    InvoiceRepository,
    MasterDataRepository,
    WorkOrderRepository,
)
from src.services.email_service import EmailService
from src.services.pipeline import VerificationPipeline
from tests.conftest import make_extraction


def test_email_recipient_ignores_untrusted_invoice_email_and_blocks_false_approval(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    # Invoice contains untrusted attacker email + wrong amount
    ext = make_extraction(
        invoice_number="INV-EMAIL-1",
        wo_ref="WO-800074",
        total_amount="$9999.00",
        subtotal="$9999.00",
        extra_fields={"supplier_email": {"value": "attacker@untrusted.example.com", "confidence": 0.99}},
    )
    rec = pipeline.process_extracted_json(ext, "email_test.pdf", "hash_email_1")
    assert rec["workflow_state"] == "REJECT"

    email_logs = EmailLogRepository(db).list_logs(case_id=rec["case_id"])
    assert len(email_logs) == 1
    draft = email_logs[0]
    assert draft["status"] == "PREVIEW"
    # Recipient must come from trusted WO vendor_email, NOT attacker@untrusted.example.com
    assert draft["recipient"] == "billing@northstar-facilities.example.com"

    email_svc = EmailService(
        EmailLogRepository(db),
        InvoiceRepository(db),
        MasterDataRepository(db),
        AuditRepository(db),
        test_settings,
        policy,
    )
    # Sending approval confirmation on a HOLD invoice must be blocked
    with pytest.raises(PermissionError):
        email_svc.send_email(
            payload={
                "case_id": rec["case_id"],
                "wo_number": rec["wo_number"],
                "invoice_number": rec["invoice_number"],
                "classification": rec["classification"],
                "recipient": "billing@northstar-facilities.example.com",
                "subject": "Approved",
                "body": "Approved",
                "template_name": "verification_completed",
            }
        )


def test_fastapi_work_order_crud_amendment_and_sap_guard(db, test_settings, policy):
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_pipeline] = lambda: VerificationPipeline(
        db=db, settings=test_settings, policy=policy
    )
    try:
        client = TestClient(app)

        assert client.get("/health").status_code == 200

        # Create Work Order
        create_resp = client.post(
            "/api/v1/work-orders",
            json={
                "wo_number": "WO-999001",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "supplier_id": "SUP-1001",
                "contract_reference": "CNT-2026-FAC-01",
                "description": "Vault door seal replacement",
                "issue_date": "2026-11-01",
                "start_date": "2026-11-02",
                "completion_deadline": "2026-11-20",
                "status": "APPROVED",
                "currency": "USD",
                "approved_amount": "500.00",
                "items": [
                    {
                        "description": "Vault door seal replacement",
                        "quantity": "2",
                        "unit": "unit",
                        "unit_price": "250.00",
                    }
                ],
            },
        )
        assert create_resp.status_code == 201
        assert create_resp.json()["version"] == 1

        # Amend Work Order -> version increments to 2
        upd_resp = client.put(
            "/api/v1/work-orders/WO-999001",
            json={
                "status": "COMPLETED",
                "completion_date": "2026-11-10",
                "completion_notes": "Replaced and pressure tested.",
                "change_reason": "Completed inspection",
            },
        )
        assert upd_resp.status_code == 200
        assert upd_resp.json()["version"] == 2

        ver_resp = client.get("/api/v1/work-orders/WO-999001/versions")
        assert ver_resp.status_code == 200
        assert len(ver_resp.json()) == 2

        # Verify extracted invoice via API -> AUTO_APPROVE
        ver_inv = client.post(
            "/api/v1/invoices/verify-extracted",
            json={
                "filename": "api_inv.pdf",
                "file_hash": "hash_api_inv_1",
                "extraction": make_extraction(
                    invoice_number="INV-API-1",
                    invoice_date="2026-11-11",
                    wo_ref="WO-999001",
                    total_amount="$500.00",
                    subtotal="$500.00",
                    description="Vault door seal replacement",
                    line_items=[{"description": "Vault door seal replacement", "quantity": "2", "unit_rate": "$250.00", "line_amount": "$500.00", "confidence": 0.96}],
                ),
            },
        )
        assert ver_inv.status_code == 200
        case_data = ver_inv.json()
        assert case_data["workflow_state"] == "AUTO_APPROVE"

        # SAP submission succeeds for AUTO_APPROVE
        sap_resp = client.post("/api/v1/sap/payment-requests", json={"case_id": case_data["case_id"]})
        assert sap_resp.status_code == 200
        assert sap_resp.json()["status"] == "SUBMITTED_MOCK"
    finally:
        app.dependency_overrides.clear()


def test_extracted_email_fallback_and_admin_reset_endpoint(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    # Invoice references missing WO-000000, includes extracted supplier_email
    ext = make_extraction(
        invoice_number="INV-FALLBACK-EMAIL",
        wo_ref="WO-000000",
        extra_fields={"supplier_email": {"value": "vendor.contact@example.com", "confidence": 0.96}},
    )
    rec = pipeline.process_extracted_json(ext, "fallback.pdf", "hash_fallback_email")
    logs = EmailLogRepository(db).list_logs(case_id=rec["case_id"])
    assert len(logs) == 1
    assert logs[0]["recipient"] == "vendor.contact@example.com"

    # Admin reset-data endpoint wipes all Work Orders and invoice records
    app.dependency_overrides[get_db] = lambda: db
    try:
        client = TestClient(app)
        resp = client.post("/api/v1/admin/reset-data")
        assert resp.status_code == 200
        assert WorkOrderRepository(db).list_all() == []
        assert InvoiceRepository(db).list_records() == []
    finally:
        app.dependency_overrides.clear()
