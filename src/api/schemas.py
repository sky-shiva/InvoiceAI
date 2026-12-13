"""Pydantic request and response schemas for FastAPI endpoints."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class WorkOrderItemIn(BaseModel):
    description: str
    quantity: str | float
    unit: str = "unit"
    unit_price: str | float
    line_amount: str | float | None = None


class WorkOrderCreate(BaseModel):
    wo_number: str = Field(..., min_length=2)
    vendor_name: str
    vendor_email: str | None = None
    customer_name: str | None = None
    supplier_id: str | None = None
    contract_reference: str | None = None
    service_category: str = "Facilities Maintenance"
    site_location: str | None = None
    branch_name: str | None = None
    field_ticket_ref: str | None = None
    authorized_scope: str | None = None
    document_warning: str | None = None
    description: str
    issue_date: str
    start_date: str
    completion_deadline: str
    completion_date: str | None = None
    status: str = "APPROVED"
    currency: str = "USD"
    approved_amount: str | float
    completion_notes: str | None = None
    classification: str | None = None
    is_retrospective: bool = False
    items: list[WorkOrderItemIn] = Field(default_factory=list)
    actor: str = "admin"
    change_reason: str = "API creation"


class WorkOrderUpdate(BaseModel):
    vendor_name: str | None = None
    vendor_email: str | None = None
    customer_name: str | None = None
    supplier_id: str | None = None
    contract_reference: str | None = None
    service_category: str | None = None
    site_location: str | None = None
    branch_name: str | None = None
    field_ticket_ref: str | None = None
    authorized_scope: str | None = None
    document_warning: str | None = None
    description: str | None = None
    issue_date: str | None = None
    start_date: str | None = None
    completion_deadline: str | None = None
    completion_date: str | None = None
    status: str | None = None
    currency: str | None = None
    approved_amount: str | float | None = None
    completion_notes: str | None = None
    classification: str | None = None
    is_retrospective: bool | None = None
    items: list[WorkOrderItemIn] | None = None
    actor: str = "admin"
    change_reason: str = "Work Order amendment"


class ExtractedVerificationRequest(BaseModel):
    filename: str
    file_hash: str
    extraction: dict[str, Any]
    actor: str = "api_user"


class CaseOverrideRequest(BaseModel):
    workflow_state: str
    classification: str
    rationale: str
    actor: str = "reviewer"
    reason: str


class ExcelGenerateRequest(BaseModel):
    case_ids: list[str] | None = None
    filename: str | None = None


class EmailDraftRequest(BaseModel):
    case_id: str
    template_name: str | None = None


class EmailSendRequest(BaseModel):
    email_id: int | None = None
    case_id: str | None = None
    wo_number: str | None = None
    invoice_number: str | None = None
    classification: str | None = None
    recipient: str | None = None
    cc: str | None = None
    subject: str | None = None
    body: str | None = None
    template_name: str = "payment_review_required"
    actor: str = "admin"


class SapSubmitRequest(BaseModel):
    case_id: str
    actor: str = "admin"
