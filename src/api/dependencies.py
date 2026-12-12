"""Shared FastAPI dependency wiring."""

from __future__ import annotations

from fastapi import Depends

from config.settings import get_settings
from src.db.database import DatabaseManager, get_db_manager
from src.db.repositories import (
    AuditRepository,
    EmailLogRepository,
    InvoiceRepository,
    MasterDataRepository,
    seed_sample_data,
)
from src.services.email_service import EmailService
from src.services.pipeline import VerificationPipeline
from src.services.wo_extractor import WorkOrderIngestionService


def get_db() -> DatabaseManager:
    db = get_db_manager(get_settings().database_path)
    seed_sample_data(db)
    return db


def get_pipeline(db: DatabaseManager = Depends(get_db)) -> VerificationPipeline:
    return VerificationPipeline(db)


def get_wo_ingestion(db: DatabaseManager = Depends(get_db)) -> WorkOrderIngestionService:
    return WorkOrderIngestionService(db)


def get_email_service(db: DatabaseManager = Depends(get_db)) -> EmailService:
    return EmailService(
        EmailLogRepository(db),
        InvoiceRepository(db),
        MasterDataRepository(db),
        AuditRepository(db),
    )
