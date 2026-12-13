"""FastAPI application entrypoint for SmartInvoice AI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from config.settings import get_settings
from src.api.dependencies import get_db, get_email_service, get_pipeline, get_wo_ingestion
from src.api.schemas import (
    CaseOverrideRequest,
    EmailDraftRequest,
    EmailSendRequest,
    ExcelGenerateRequest,
    ExtractedVerificationRequest,
    SapSubmitRequest,
    WorkOrderCreate,
    WorkOrderUpdate,
)
from src.db.database import DatabaseManager
from src.db.repositories import (
    AuditRepository,
    BatchRepository,
    EmailLogRepository,
    InvoiceRepository,
    MasterDataRepository,
    SapRepository,
    WorkOrderRepository,
    reset_all_data,
    seed_sample_data,
)
from src.services.email_service import EmailService
from src.services.excel_reporter import generate_excel_report
from src.services.pipeline import VerificationPipeline
from src.services.wo_extractor import WorkOrderIngestionService


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    db = get_db_manager_init()
    yield


def get_db_manager_init() -> DatabaseManager:
    db = get_db()
    seed_sample_data(db)
    return db


app = FastAPI(
    title="SmartInvoice AI Enterprise API",
    version="1.0.0",
    description="Work Order management, invoice verification, classification, Excel reporting, mock SAP & email APIs.",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "smartinvoice-ai"}


# ---------------------------------------------------------------------------
# Work Orders API
# ---------------------------------------------------------------------------


@app.post("/api/v1/work-orders/upload-pdf", status_code=200)
async def upload_work_order_pdfs(
    files: list[UploadFile] = File(...),
    update_if_exists: bool = Query(default=True),
    wo_service: WorkOrderIngestionService = Depends(get_wo_ingestion),
) -> list[dict[str, Any]]:
    raw_files: list[tuple[str, bytes]] = []
    for f in files:
        raw_files.append((f.filename or "work_order.pdf", await f.read()))
    return wo_service.ingest_files(raw_files, update_if_exists=update_if_exists, actor="api_wo_pdf")


@app.post("/api/v1/work-orders", status_code=201)
def create_work_order(
    payload: WorkOrderCreate,
    db: DatabaseManager = Depends(get_db),
) -> dict[str, Any]:
    repo = WorkOrderRepository(db)
    if repo.get_by_number(payload.wo_number):
        raise HTTPException(status_code=409, detail=f"Work Order '{payload.wo_number}' already exists.")
    data = payload.model_dump(exclude={"items", "actor", "change_reason"})
    items = [it.model_dump() for it in payload.items]
    wo = repo.create(data, items=items, actor=payload.actor, reason=payload.change_reason)
    AuditRepository(db).log("WORK_ORDER", wo["wo_number"], "CREATED", actor=payload.actor, details={"version": 1})
    return wo


@app.get("/api/v1/work-orders")
def list_work_orders(
    search: str | None = Query(default=None),
    status: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[dict[str, Any]]:
    return WorkOrderRepository(db).list_all(search=search, status=status)


@app.get("/api/v1/work-orders/{wo_number}")
def get_work_order(wo_number: str, db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    wo = WorkOrderRepository(db).get_by_number(wo_number)
    if not wo:
        raise HTTPException(status_code=404, detail=f"Work Order '{wo_number}' not found.")
    return wo


@app.put("/api/v1/work-orders/{wo_number}")
def update_work_order(
    wo_number: str,
    payload: WorkOrderUpdate,
    db: DatabaseManager = Depends(get_db),
) -> dict[str, Any]:
    repo = WorkOrderRepository(db)
    updates = payload.model_dump(exclude={"items", "actor", "change_reason"}, exclude_none=True)
    items = [it.model_dump() for it in payload.items] if payload.items is not None else None
    wo = repo.update(
        wo_number,
        updates=updates,
        items=items,
        actor=payload.actor,
        reason=payload.change_reason,
    )
    if not wo:
        raise HTTPException(status_code=404, detail=f"Work Order '{wo_number}' not found.")
    AuditRepository(db).log(
        "WORK_ORDER",
        wo["wo_number"],
        "UPDATED",
        actor=payload.actor,
        details={"version": wo["version"], "reason": payload.change_reason},
    )
    return wo


@app.get("/api/v1/work-orders/{wo_number}/versions")
def get_work_order_versions(wo_number: str, db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    repo = WorkOrderRepository(db)
    if not repo.get_by_number(wo_number):
        raise HTTPException(status_code=404, detail=f"Work Order '{wo_number}' not found.")
    return repo.get_versions(wo_number)


@app.delete("/api/v1/work-orders/{wo_number}")
def delete_work_order(wo_number: str, db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    repo = WorkOrderRepository(db)
    if not repo.delete(wo_number):
        raise HTTPException(status_code=404, detail=f"Work Order '{wo_number}' not found.")
    AuditRepository(db).log("WORK_ORDER", wo_number.upper(), "DELETED", actor="api")
    return {"deleted": wo_number.upper()}


# ---------------------------------------------------------------------------
# Master Data (Synthetic UC05 Suppliers, Contracts, Contacts, GL Mappings)
# ---------------------------------------------------------------------------


@app.get("/api/v1/master/suppliers")
def list_suppliers(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return MasterDataRepository(db).list_suppliers()


@app.get("/api/v1/master/contracts")
def list_contracts(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return MasterDataRepository(db).list_contracts()


@app.get("/api/v1/master/contacts")
def list_contacts(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return MasterDataRepository(db).list_contacts()


@app.get("/api/v1/master/gl-mappings")
def list_gl_mappings(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return MasterDataRepository(db).list_gl_mappings()


# ---------------------------------------------------------------------------
# Invoice Batch Processing & Verification API
# ---------------------------------------------------------------------------


@app.post("/api/v1/invoices/process-batch")
async def process_invoice_batch(
    files: list[UploadFile] = File(...),
    pipeline: VerificationPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    raw_files: list[tuple[str, bytes]] = []
    for f in files:
        raw_files.append((f.filename or "upload.pdf", await f.read()))
    return pipeline.process_batch(raw_files, actor="api_upload", generate_report=True)


@app.post("/api/v1/invoices/verify-extracted")
def verify_extracted_invoice(
    payload: ExtractedVerificationRequest,
    pipeline: VerificationPipeline = Depends(get_pipeline),
) -> dict[str, Any]:
    return pipeline.process_extracted_json(
        extraction=payload.extraction,
        filename=payload.filename,
        file_hash=payload.file_hash,
        actor=payload.actor,
    )


@app.get("/api/v1/invoices")
def list_invoice_cases(
    batch_id: str | None = Query(default=None),
    workflow_state: str | None = Query(default=None),
    classification: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[dict[str, Any]]:
    return InvoiceRepository(db).list_records(
        batch_id=batch_id,
        workflow_state=workflow_state,
        classification=classification,
    )


@app.get("/api/v1/invoices/{case_id}")
def get_invoice_case(case_id: str, db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    rec = InvoiceRepository(db).get_by_case_id(case_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    return rec


@app.post("/api/v1/invoices/{case_id}/override")
def override_invoice_case(
    case_id: str,
    payload: CaseOverrideRequest,
    db: DatabaseManager = Depends(get_db),
) -> dict[str, Any]:
    inv_repo = InvoiceRepository(db)
    rec = inv_repo.update_override(
        case_id=case_id,
        workflow_state=payload.workflow_state,
        classification=payload.classification,
        rationale=payload.rationale,
        actor=payload.actor,
        reason=payload.reason,
    )
    if not rec:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    AuditRepository(db).log(
        "INVOICE_CASE",
        case_id,
        "HUMAN_OVERRIDE",
        actor=payload.actor,
        case_id=case_id,
        details={
            "workflow_state": payload.workflow_state,
            "classification": payload.classification,
            "reason": payload.reason,
        },
    )
    return rec


@app.get("/api/v1/batches")
def list_batches(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return BatchRepository(db).list_recent()


# ---------------------------------------------------------------------------
# Excel Reporting API
# ---------------------------------------------------------------------------


@app.post("/api/v1/reports/excel")
def create_excel_report(
    payload: ExcelGenerateRequest,
    db: DatabaseManager = Depends(get_db),
) -> dict[str, Any]:
    inv_repo = InvoiceRepository(db)
    if payload.case_ids:
        records = [r for cid in payload.case_ids if (r := inv_repo.get_by_case_id(cid))]
    else:
        records = inv_repo.list_records(limit=500)
    if not records:
        raise HTTPException(status_code=400, detail="No processed invoice records available for report generation.")

    wo_map = {w["wo_number"].upper(): w for w in WorkOrderRepository(db).list_all()}
    path = generate_excel_report(records, work_orders_by_num=wo_map, filename=payload.filename)
    for rec in records:
        inv_repo.update_report_path(rec["case_id"], str(path))
    AuditRepository(db).log(
        "EXCEL_REPORT",
        path.name,
        "GENERATED",
        actor="api",
        details={"row_count": len(records), "path": str(path)},
    )
    return {"filename": path.name, "path": str(path), "rows": len(records)}


@app.get("/api/v1/reports/excel/download/{filename}")
def download_excel_report(filename: str):
    settings = get_settings()
    safe_name = Path(filename).name
    target = settings.output_dir / safe_name
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Report file not found.")
    return FileResponse(
        path=str(target),
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        filename=safe_name,
    )


# ---------------------------------------------------------------------------
# Mock SAP Payment Request API
# ---------------------------------------------------------------------------


@app.post("/api/v1/sap/payment-requests")
def submit_sap_payment_request(
    payload: SapSubmitRequest,
    db: DatabaseManager = Depends(get_db),
) -> dict[str, Any]:
    rec = InvoiceRepository(db).get_by_case_id(payload.case_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Case '{payload.case_id}' not found.")
    if rec.get("workflow_state") != "AUTO_APPROVE":
        raise HTTPException(
            status_code=400,
            detail=f"Case '{payload.case_id}' is in state '{rec.get('workflow_state')}' and cannot be submitted to SAP without AUTO_APPROVE.",
        )
    sap_rec = SapRepository(db).submit_request(payload.case_id, rec["payment_request_json"])
    AuditRepository(db).log(
        "SAP_PAYMENT",
        sap_rec["sap_request_id"],
        "SUBMITTED_MOCK_SAP",
        actor=payload.actor,
        case_id=payload.case_id,
    )
    return sap_rec


@app.get("/api/v1/sap/payment-requests")
def list_sap_payment_requests(db: DatabaseManager = Depends(get_db)) -> list[dict[str, Any]]:
    return SapRepository(db).list_all()


# ---------------------------------------------------------------------------
# Email Automation API
# ---------------------------------------------------------------------------


@app.post("/api/v1/emails/draft")
def draft_email(
    payload: EmailDraftRequest,
    db: DatabaseManager = Depends(get_db),
    email_svc: EmailService = Depends(get_email_service),
) -> dict[str, Any]:
    rec = InvoiceRepository(db).get_by_case_id(payload.case_id)
    if not rec:
        raise HTTPException(status_code=404, detail=f"Case '{payload.case_id}' not found.")
    wo = WorkOrderRepository(db).get_by_number(rec.get("wo_number"))
    return email_svc.create_preview_log(rec, work_order=wo, template_key=payload.template_name, auto_send_override=False)


@app.post("/api/v1/emails/send")
def send_email_endpoint(
    payload: EmailSendRequest,
    email_svc: EmailService = Depends(get_email_service),
) -> dict[str, Any]:
    try:
        if payload.email_id is not None:
            return email_svc.send_email(email_id=payload.email_id, actor=payload.actor)
        if not (payload.recipient and payload.subject and payload.body):
            raise HTTPException(status_code=400, detail="recipient, subject, and body are required when email_id is omitted.")
        return email_svc.send_email(
            payload=payload.model_dump(exclude={"email_id", "actor"}),
            actor=payload.actor,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/emails/logs")
def list_email_logs(
    case_id: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[dict[str, Any]]:
    return EmailLogRepository(db).list_logs(case_id=case_id)


# ---------------------------------------------------------------------------
# Audit Trail API
# ---------------------------------------------------------------------------


@app.get("/api/v1/audit-logs")
def list_audit_logs(
    case_id: str | None = Query(default=None),
    entity_type: str | None = Query(default=None),
    db: DatabaseManager = Depends(get_db),
) -> list[dict[str, Any]]:
    return AuditRepository(db).list_logs(case_id=case_id, entity_type=entity_type)


@app.delete("/api/v1/invoices/{case_id}")
def delete_invoice_case(case_id: str, db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    if not InvoiceRepository(db).delete_case(case_id):
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")
    AuditRepository(db).log("INVOICE_CASE", case_id, "DELETED", actor="api")
    return {"deleted": case_id}


@app.post("/api/v1/invoices/reverify-all")
def reverify_all_invoices(pipeline: VerificationPipeline = Depends(get_pipeline)) -> list[dict[str, Any]]:
    records = pipeline.invoice_repo.list_records(limit=500)
    updated = []
    for rec in records:
        if isinstance(rec.get("extraction_json"), dict):
            updated.append(
                pipeline.process_extracted_json(
                    extraction=rec["extraction_json"],
                    filename=rec["filename"],
                    file_hash=rec["file_hash"],
                    batch_id=rec.get("batch_id"),
                    actor="api_reverify_all",
                )
            )
    return updated


@app.post("/api/v1/admin/reset-data")
def admin_reset_data(db: DatabaseManager = Depends(get_db)) -> dict[str, Any]:
    counts = reset_all_data(db, output_dir=get_settings().output_dir)
    return {"status": "reset_complete", "deleted": counts}
