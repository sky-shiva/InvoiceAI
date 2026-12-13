"""Relational SQLite schema definitions for SmartInvoice AI."""

from __future__ import annotations

from src.db.database import DatabaseManager

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS suppliers (
    supplier_id TEXT PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    vendor_email TEXT NOT NULL,
    tax_id TEXT,
    payment_terms TEXT NOT NULL DEFAULT 'Net 30',
    bank_account_last4 TEXT,
    bank_routing_code TEXT,
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS contracts (
    contract_ref TEXT PRIMARY KEY,
    supplier_id TEXT NOT NULL,
    service_category TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    valid_from TEXT NOT NULL,
    valid_to TEXT NOT NULL,
    max_limit TEXT NOT NULL,
    payment_terms TEXT NOT NULL DEFAULT 'Net 30',
    tax_rate_pct TEXT NOT NULL DEFAULT '0.00',
    permitted_variance_pct TEXT NOT NULL DEFAULT '2.00',
    status TEXT NOT NULL DEFAULT 'ACTIVE',
    FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id)
);

CREATE TABLE IF NOT EXISTS rate_cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    contract_ref TEXT NOT NULL,
    service_code TEXT NOT NULL,
    description TEXT NOT NULL,
    unit TEXT NOT NULL,
    unit_price TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    FOREIGN KEY (contract_ref) REFERENCES contracts(contract_ref) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS contacts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    role TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    email TEXT NOT NULL,
    department TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS gl_mappings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_category TEXT NOT NULL UNIQUE,
    accounting_unit TEXT NOT NULL,
    gl_account TEXT NOT NULL,
    cost_center TEXT NOT NULL,
    approval_threshold TEXT NOT NULL,
    approver_role TEXT NOT NULL,
    approver_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS work_orders (
    wo_number TEXT PRIMARY KEY,
    vendor_name TEXT NOT NULL,
    vendor_email TEXT,
    customer_name TEXT,
    supplier_id TEXT,
    contract_reference TEXT,
    service_category TEXT NOT NULL DEFAULT 'Facilities Maintenance',
    site_location TEXT,
    branch_name TEXT,
    field_ticket_ref TEXT,
    authorized_scope TEXT,
    document_warning TEXT,
    description TEXT NOT NULL,
    issue_date TEXT NOT NULL,
    start_date TEXT NOT NULL,
    completion_deadline TEXT NOT NULL,
    completion_date TEXT,
    status TEXT NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD',
    approved_amount TEXT NOT NULL,
    completion_notes TEXT,
    classification TEXT,
    is_retrospective INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS work_order_items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wo_number TEXT NOT NULL,
    description TEXT NOT NULL,
    quantity TEXT NOT NULL,
    unit TEXT NOT NULL,
    unit_price TEXT NOT NULL,
    line_amount TEXT NOT NULL,
    FOREIGN KEY (wo_number) REFERENCES work_orders(wo_number) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS work_order_versions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    wo_number TEXT NOT NULL,
    version INTEGER NOT NULL,
    changed_by TEXT NOT NULL,
    change_reason TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    changed_at TEXT NOT NULL,
    FOREIGN KEY (wo_number) REFERENCES work_orders(wo_number) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS invoice_batches (
    batch_id TEXT PRIMARY KEY,
    total_files INTEGER NOT NULL DEFAULT 0,
    processed_count INTEGER NOT NULL DEFAULT 0,
    failed_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS invoice_records (
    case_id TEXT PRIMARY KEY,
    batch_id TEXT,
    filename TEXT NOT NULL,
    file_hash TEXT NOT NULL,
    invoice_number TEXT,
    invoice_date TEXT,
    supplier_name TEXT,
    wo_number TEXT,
    wo_version_used INTEGER,
    currency TEXT,
    invoice_amount TEXT,
    approved_amount TEXT,
    payment_amount_requested TEXT,
    extraction_confidence REAL,
    extraction_needs_review INTEGER NOT NULL DEFAULT 1,
    workflow_state TEXT NOT NULL,
    classification TEXT NOT NULL,
    classification_rationale TEXT NOT NULL,
    processing_status TEXT NOT NULL,
    error_message TEXT,
    extraction_json TEXT,
    comparison_json TEXT,
    semantic_json TEXT,
    payment_request_json TEXT,
    human_override_by TEXT,
    human_override_reason TEXT,
    report_path TEXT,
    email_status TEXT NOT NULL DEFAULT 'NOT_GENERATED',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_invoice_number ON invoice_records(invoice_number);
CREATE INDEX IF NOT EXISTS idx_invoice_hash ON invoice_records(file_hash);
CREATE INDEX IF NOT EXISTS idx_invoice_wo ON invoice_records(wo_number);

CREATE TABLE IF NOT EXISTS sap_payment_requests (
    sap_request_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    wo_number TEXT,
    invoice_number TEXT,
    supplier_id TEXT,
    amount TEXT,
    currency TEXT,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL,
    submitted_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS email_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT,
    wo_number TEXT,
    invoice_number TEXT,
    classification TEXT,
    recipient TEXT NOT NULL,
    cc TEXT,
    subject TEXT NOT NULL,
    body TEXT NOT NULL,
    template_name TEXT NOT NULL,
    provider TEXT NOT NULL,
    status TEXT NOT NULL,
    error_message TEXT,
    sent_at TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    action TEXT NOT NULL,
    actor TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""


def init_schema(db: DatabaseManager) -> None:
    """Create all tables and indexes if they do not already exist, and run safe column migrations."""
    with db.connection() as conn:
        conn.executescript(SCHEMA_SQL)
        existing_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(work_orders)").fetchall()
        }
        new_cols = {
            "customer_name": "TEXT",
            "branch_name": "TEXT",
            "field_ticket_ref": "TEXT",
            "authorized_scope": "TEXT",
            "document_warning": "TEXT",
        }
        for col, col_type in new_cols.items():
            if col not in existing_cols:
                conn.execute(f"ALTER TABLE work_orders ADD COLUMN {col} {col_type}")
