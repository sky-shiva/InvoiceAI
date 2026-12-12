"""Shared pytest fixtures for SmartInvoice AI tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from config.settings import PROJECT_ROOT, Settings, get_policy
from src.db.database import DatabaseManager
from src.db.repositories import WorkOrderRepository, seed_sample_data


def _seed_test_work_orders(manager: DatabaseManager) -> None:
    wo_repo = WorkOrderRepository(manager)
    test_wos = [
        (
            {
                "wo_number": "WO-800074",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "supplier_id": "SUP-1001",
                "contract_reference": "CNT-2026-FAC-01",
                "service_category": "Vault & Lock Maintenance",
                "site_location": "Riverside Branch",
                "description": "Vault maintenance services and safe-deposit lock maintenance at Riverside Branch",
                "issue_date": "2026-08-01",
                "start_date": "2026-08-05",
                "completion_deadline": "2026-08-20",
                "completion_date": "2026-08-11",
                "status": "COMPLETED",
                "currency": "USD",
                "approved_amount": "400.00",
                "completion_notes": "Technician completed the authorized service; site representative signed the completion record.",
            },
            [
                {
                    "description": "Safe-deposit lock maintenance",
                    "quantity": "4",
                    "unit": "unit",
                    "unit_price": "100.00",
                    "line_amount": "400.00",
                }
            ],
        ),
        (
            {
                "wo_number": "WO-800075",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "supplier_id": "SUP-1001",
                "contract_reference": "CNT-2026-FAC-01",
                "service_category": "Vault & Lock Maintenance",
                "site_location": "Riverside Branch",
                "description": "Safe-deposit lock maintenance at Riverside Branch",
                "issue_date": "2026-08-01",
                "start_date": "2026-08-05",
                "completion_deadline": "2026-08-20",
                "completion_date": "2026-08-12",
                "status": "COMPLETED",
                "currency": "USD",
                "approved_amount": "400.00",
                "completion_notes": "Technician completed the authorized service; site representative signed the completion record.",
            },
            [
                {
                    "description": "Safe-deposit lock maintenance",
                    "quantity": "4",
                    "unit": "unit",
                    "unit_price": "100.00",
                    "line_amount": "400.00",
                }
            ],
        ),
        (
            {
                "wo_number": "WO-800080",
                "vendor_name": "Apex HVAC & Mechanical Inc",
                "vendor_email": "ap-invoices@apex-hvac.example.com",
                "supplier_id": "SUP-1002",
                "contract_reference": "CNT-2026-HVAC-02",
                "service_category": "HVAC Maintenance",
                "site_location": "Northgate Operations Center",
                "description": "Quarterly chiller inspection and HEPA filter replacement",
                "issue_date": "2026-09-01",
                "start_date": "2026-09-05",
                "completion_deadline": "2026-09-30",
                "completion_date": "2026-09-18",
                "status": "COMPLETED",
                "currency": "USD",
                "approved_amount": "600.00",
                "completion_notes": "Completed quarterly chiller inspection and replaced 4 HEPA filters; verified airflow.",
            },
            [
                {"description": "Quarterly chiller inspection", "quantity": "1", "unit": "visit", "unit_price": "300.00", "line_amount": "300.00"},
                {"description": "HEPA filter replacement", "quantity": "4", "unit": "unit", "unit_price": "75.00", "line_amount": "300.00"},
            ],
        ),
        (
            {
                "wo_number": "WO-800081",
                "vendor_name": "Summit Security Systems Corp",
                "vendor_email": "accounts@summit-security.example.com",
                "supplier_id": "SUP-1003",
                "contract_reference": "CNT-2026-SEC-03",
                "service_category": "Security Access Control",
                "site_location": "Downtown Vault Annex",
                "description": "Branch badge reader calibration",
                "issue_date": "2026-10-01",
                "start_date": "2026-10-03",
                "completion_deadline": "2026-10-25",
                "completion_date": None,
                "status": "ACTIVE",
                "currency": "USD",
                "approved_amount": "450.00",
                "completion_notes": "Work scheduled; technician visit pending sign-off.",
            },
            [
                {"description": "Branch badge reader calibration", "quantity": "3", "unit": "unit", "unit_price": "150.00", "line_amount": "450.00"}
            ],
        ),
        (
            {
                "wo_number": "WO-800082",
                "vendor_name": "Northstar Facilities LLC",
                "vendor_email": "billing@northstar-facilities.example.com",
                "supplier_id": "SUP-1001",
                "contract_reference": "CNT-2026-FAC-01",
                "service_category": "Vault & Lock Maintenance",
                "site_location": "Westside Branch",
                "description": "Emergency vault door hinge adjustment (cancelled prior to dispatch)",
                "issue_date": "2026-07-01",
                "start_date": "2026-07-02",
                "completion_deadline": "2026-07-10",
                "completion_date": None,
                "status": "CANCELLED",
                "currency": "USD",
                "approved_amount": "250.00",
                "completion_notes": "Cancelled by branch manager prior to vendor dispatch.",
            },
            [
                {"description": "Vault maintenance services", "quantity": "2.5", "unit": "unit", "unit_price": "100.00", "line_amount": "250.00"}
            ],
        ),
        (
            {
                "wo_number": "WO-800083",
                "vendor_name": "Apex HVAC & Mechanical Inc",
                "vendor_email": "ap-invoices@apex-hvac.example.com",
                "supplier_id": "SUP-1002",
                "contract_reference": "CNT-2026-HVAC-02",
                "service_category": "HVAC Maintenance",
                "site_location": "Lakeside Branch",
                "description": "Expired preventative HVAC service window",
                "issue_date": "2025-01-01",
                "start_date": "2025-01-05",
                "completion_deadline": "2025-02-01",
                "completion_date": None,
                "status": "EXPIRED",
                "currency": "USD",
                "approved_amount": "300.00",
                "completion_notes": "Authorization expired without completion confirmation.",
            },
            [
                {"description": "Quarterly chiller inspection", "quantity": "1", "unit": "visit", "unit_price": "300.00", "line_amount": "300.00"}
            ],
        ),
    ]
    for wo_data, wo_items in test_wos:
        wo_repo.create(wo_data, wo_items, actor="test_fixture", reason="Test fixture Work Order")


@pytest.fixture
def test_settings(tmp_path: Path) -> Settings:
    settings = Settings(
        database_path=tmp_path / "test_smartinvoice.db",
        policy_config_path=PROJECT_ROOT / "config" / "policy.yaml",
        output_dir=tmp_path / "outputs",
        upload_dir=tmp_path / "uploads",
        semantic_llm_enabled=False,
        email_auto_send_enabled=False,
        email_provider="mock_mailbox",
    )
    settings.ensure_directories()
    return settings


@pytest.fixture
def db(test_settings: Settings) -> DatabaseManager:
    manager = DatabaseManager(test_settings.database_path)
    seed_sample_data(manager)
    _seed_test_work_orders(manager)
    return manager


@pytest.fixture
def policy():
    return get_policy(PROJECT_ROOT / "config" / "policy.yaml")


def make_extraction(
    invoice_number: str | None = "INV-2026-9001",
    invoice_date: str | None = "2026-08-12",
    supplier_name: str | None = "Northstar Facilities LLC",
    wo_ref: str | None = "WO-800074",
    currency: str | None = "USD",
    total_amount: str | None = "$400.00",
    subtotal: str | None = "$400.00",
    tax_amount: str | None = None,
    description: str | None = "Safe-deposit lock maintenance",
    score: float = 0.96,
    needs_review: bool = False,
    issues: list[str] | None = None,
    line_items: list[dict[str, Any]] | None = None,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fields: dict[str, Any] = {}
    if invoice_number is not None:
        fields["invoice_number"] = {"value": invoice_number, "confidence": 0.97}
    if invoice_date is not None:
        fields["invoice_date"] = {"value": invoice_date, "confidence": 0.97}
    if supplier_name is not None:
        fields["supplier_name"] = {"value": supplier_name, "confidence": 0.97}
    if wo_ref is not None:
        fields["work_order_reference"] = {"value": wo_ref, "confidence": 0.97}
    if currency is not None:
        fields["currency"] = {"value": currency, "confidence": 0.97}
    if subtotal is not None:
        fields["subtotal"] = {"value": subtotal, "confidence": 0.97}
    if tax_amount is not None:
        fields["tax_amount"] = {"value": tax_amount, "confidence": 0.97}
    if total_amount is not None:
        fields["total_amount"] = {"value": total_amount, "confidence": 0.97}
    if description is not None:
        fields["description"] = {"value": description, "confidence": 0.97}
    if extra_fields:
        fields.update(extra_fields)

    items = line_items if line_items is not None else [
        {
            "description": description or "Safe-deposit lock maintenance",
            "quantity": "4",
            "unit_rate": "$100.00",
            "line_amount": total_amount or "$400.00",
            "confidence": 0.95,
        }
    ]
    return {
        "document_type": "invoice",
        "fields": fields,
        "line_items": items,
        "extraction_confidence": {
            "score": score,
            "needs_review": needs_review,
            "issues": issues or [],
        },
    }
