"""Data-access repositories and synthetic UC05 sample seeding."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from src.db.database import DatabaseManager
from src.db.models import init_schema


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dec_str(val: Any) -> str:
    return str(Decimal(str(val)).quantize(Decimal("0.01")))


class WorkOrderRepository:
    """CRUD, search, and amendment/version tracking for Work Orders."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(
        self,
        data: dict[str, Any],
        items: list[dict[str, Any]] | None = None,
        actor: str = "system",
        reason: str = "Initial creation",
    ) -> dict[str, Any]:
        now = utc_now()
        wo_number = data["wo_number"].strip().upper()
        items = items or []

        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO work_orders (
                    wo_number, vendor_name, vendor_email, customer_name, supplier_id,
                    contract_reference, service_category, site_location, branch_name,
                    field_ticket_ref, authorized_scope, document_warning,
                    description, issue_date, start_date, completion_deadline,
                    completion_date, status, currency, approved_amount,
                    completion_notes, classification, is_retrospective,
                    created_at, updated_at, version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    wo_number,
                    data["vendor_name"],
                    data.get("vendor_email"),
                    data.get("customer_name"),
                    data.get("supplier_id"),
                    data.get("contract_reference"),
                    data.get("service_category", "Facilities Maintenance"),
                    data.get("site_location"),
                    data.get("branch_name") or data.get("site_location"),
                    data.get("field_ticket_ref"),
                    data.get("authorized_scope"),
                    data.get("document_warning"),
                    data["description"],
                    data["issue_date"],
                    data["start_date"],
                    data["completion_deadline"],
                    data.get("completion_date"),
                    data.get("status", "APPROVED").upper(),
                    data.get("currency", "USD").upper(),
                    _dec_str(data["approved_amount"]),
                    data.get("completion_notes"),
                    data.get("classification"),
                    1 if data.get("is_retrospective") else 0,
                    now,
                    now,
                ),
            )
            self._insert_items(conn, wo_number, items)
            snapshot = self._fetch_snapshot(conn, wo_number)
            conn.execute(
                """
                INSERT INTO work_order_versions (
                    wo_number, version, changed_by, change_reason, snapshot_json, changed_at
                ) VALUES (?, 1, ?, ?, ?, ?)
                """,
                (wo_number, actor, reason, json.dumps(snapshot, ensure_ascii=False), now),
            )
        return self.get_by_number(wo_number)  # type: ignore[return-value]

    def _insert_items(
        self, conn: Any, wo_number: str, items: list[dict[str, Any]]
    ) -> None:
        for item in items:
            qty = Decimal(str(item["quantity"]))
            price = Decimal(str(item["unit_price"]))
            raw_line = item.get("line_amount")
            line_amt = Decimal(str(raw_line)) if raw_line not in (None, "") else (qty * price)
            conn.execute(
                """
                INSERT INTO work_order_items (
                    wo_number, description, quantity, unit, unit_price, line_amount
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    wo_number,
                    item["description"],
                    str(qty),
                    item.get("unit", "unit"),
                    _dec_str(price),
                    _dec_str(line_amt),
                ),
            )

    def _fetch_snapshot(self, conn: Any, wo_number: str) -> dict[str, Any] | None:
        row = conn.execute(
            "SELECT * FROM work_orders WHERE wo_number = ?", (wo_number,)
        ).fetchone()
        if not row:
            return None
        wo = dict(row)
        wo["is_retrospective"] = bool(wo["is_retrospective"])
        item_rows = conn.execute(
            "SELECT id, wo_number, description, quantity, unit, unit_price, line_amount "
            "FROM work_order_items WHERE wo_number = ? ORDER BY id",
            (wo_number,),
        ).fetchall()
        wo["items"] = [dict(r) for r in item_rows]
        return wo

    def get_by_number(self, wo_number: str | None) -> dict[str, Any] | None:
        if not wo_number:
            return None
        key = wo_number.strip().upper()
        with self.db.connection() as conn:
            wo = self._fetch_snapshot(conn, key)
            if not wo:
                # Normalized alphanumeric lookup across whole table (e.g. WO 800074 vs WO-800074)
                norm_target = "".join(ch for ch in key if ch.isalnum())
                if norm_target:
                    all_rows = conn.execute("SELECT wo_number FROM work_orders").fetchall()
                    for r in all_rows:
                        cand = r["wo_number"]
                        if "".join(ch for ch in cand.upper() if ch.isalnum()) == norm_target:
                            key = cand
                            wo = self._fetch_snapshot(conn, key)
                            break
            if not wo:
                return None
            ver_rows = conn.execute(
                "SELECT version, changed_by, change_reason, changed_at "
                "FROM work_order_versions WHERE wo_number = ? ORDER BY version DESC",
                (key,),
            ).fetchall()
            wo["versions"] = [dict(r) for r in ver_rows]
            return wo

    def list_all(self, search: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT wo_number FROM work_orders WHERE 1=1"
        params: list[Any] = []
        if search:
            like = f"%{search.strip()}%"
            query += " AND (wo_number LIKE ? OR vendor_name LIKE ? OR description LIKE ?)"
            params.extend([like, like, like])
        if status and status != "ALL":
            query += " AND UPPER(status) = ?"
            params.append(status.upper())
        query += " ORDER BY wo_number ASC"

        with self.db.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            results = []
            for r in rows:
                snap = self._fetch_snapshot(conn, r["wo_number"])
                if snap:
                    results.append(snap)
            return results

    def update(
        self,
        wo_number: str,
        updates: dict[str, Any],
        items: list[dict[str, Any]] | None = None,
        actor: str = "admin",
        reason: str = "Amendment",
    ) -> dict[str, Any] | None:
        key = wo_number.strip().upper()
        existing = self.get_by_number(key)
        if not existing:
            return None

        now = utc_now()
        new_version = int(existing["version"]) + 1
        allowed_fields = {
            "vendor_name",
            "vendor_email",
            "customer_name",
            "supplier_id",
            "contract_reference",
            "service_category",
            "site_location",
            "branch_name",
            "field_ticket_ref",
            "authorized_scope",
            "document_warning",
            "description",
            "issue_date",
            "start_date",
            "completion_deadline",
            "completion_date",
            "status",
            "currency",
            "approved_amount",
            "completion_notes",
            "classification",
            "is_retrospective",
        }

        merged = {k: existing.get(k) for k in allowed_fields}
        for k, v in updates.items():
            if k in allowed_fields and v is not None:
                if k == "approved_amount":
                    merged[k] = _dec_str(v)
                elif k in {"status", "currency"}:
                    merged[k] = str(v).upper()
                elif k == "is_retrospective":
                    merged[k] = 1 if v else 0
                else:
                    merged[k] = v

        merged["is_retrospective"] = 1 if merged["is_retrospective"] else 0

        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE work_orders SET
                    vendor_name = ?, vendor_email = ?, customer_name = ?, supplier_id = ?,
                    contract_reference = ?, service_category = ?, site_location = ?,
                    branch_name = ?, field_ticket_ref = ?, authorized_scope = ?,
                    document_warning = ?, description = ?, issue_date = ?, start_date = ?,
                    completion_deadline = ?, completion_date = ?, status = ?,
                    currency = ?, approved_amount = ?, completion_notes = ?,
                    classification = ?, is_retrospective = ?, updated_at = ?,
                    version = ?
                WHERE wo_number = ?
                """,
                (
                    merged["vendor_name"],
                    merged["vendor_email"],
                    merged["customer_name"],
                    merged["supplier_id"],
                    merged["contract_reference"],
                    merged["service_category"],
                    merged["site_location"],
                    merged["branch_name"],
                    merged["field_ticket_ref"],
                    merged["authorized_scope"],
                    merged["document_warning"],
                    merged["description"],
                    merged["issue_date"],
                    merged["start_date"],
                    merged["completion_deadline"],
                    merged["completion_date"],
                    merged["status"],
                    merged["currency"],
                    merged["approved_amount"],
                    merged["completion_notes"],
                    merged["classification"],
                    merged["is_retrospective"],
                    now,
                    new_version,
                    key,
                ),
            )
            if items is not None:
                conn.execute("DELETE FROM work_order_items WHERE wo_number = ?", (key,))
                self._insert_items(conn, key, items)
            snapshot = self._fetch_snapshot(conn, key)
            conn.execute(
                """
                INSERT INTO work_order_versions (
                    wo_number, version, changed_by, change_reason, snapshot_json, changed_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (key, new_version, actor, reason, json.dumps(snapshot, ensure_ascii=False), now),
            )
        return self.get_by_number(key)

    def get_versions(self, wo_number: str) -> list[dict[str, Any]]:
        key = wo_number.strip().upper()
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM work_order_versions WHERE wo_number = ? ORDER BY version DESC",
                (key,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["snapshot"] = json.loads(d.pop("snapshot_json"))
                out.append(d)
            return out

    def delete(self, wo_number: str) -> bool:
        key = wo_number.strip().upper()
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM work_orders WHERE wo_number = ?", (key,))
            return cur.rowcount > 0


class MasterDataRepository:
    """Read/lookup repository for synthetic Suppliers, Contracts, Rate Cards, Contacts, and GL Mappings."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def get_supplier(self, supplier_id: str | None = None, vendor_name: str | None = None) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            if supplier_id:
                row = conn.execute(
                    "SELECT * FROM suppliers WHERE supplier_id = ?", (supplier_id,)
                ).fetchone()
                if row:
                    return dict(row)
            if vendor_name:
                row = conn.execute(
                    "SELECT * FROM suppliers WHERE LOWER(vendor_name) = LOWER(?)",
                    (vendor_name.strip(),),
                ).fetchone()
                if row:
                    return dict(row)
        return None

    def list_suppliers(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM suppliers ORDER BY supplier_id").fetchall()]

    def get_contract(self, contract_ref: str | None) -> dict[str, Any] | None:
        if not contract_ref:
            return None
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM contracts WHERE contract_ref = ?", (contract_ref.strip().upper(),)
            ).fetchone()
            if not row:
                return None
            contract = dict(row)
            rates = conn.execute(
                "SELECT * FROM rate_cards WHERE contract_ref = ? ORDER BY id",
                (contract["contract_ref"],),
            ).fetchall()
            contract["rate_cards"] = [dict(r) for r in rates]
            return contract

    def list_contracts(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute("SELECT * FROM contracts ORDER BY contract_ref").fetchall()
            result = []
            for r in rows:
                c = dict(r)
                rates = conn.execute(
                    "SELECT * FROM rate_cards WHERE contract_ref = ? ORDER BY id",
                    (c["contract_ref"],),
                ).fetchall()
                c["rate_cards"] = [dict(x) for x in rates]
                result.append(c)
            return result

    def get_contact_by_role(self, role: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM contacts WHERE LOWER(role) = LOWER(?)", (role.strip(),)
            ).fetchone()
            return dict(row) if row else None

    def list_contacts(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM contacts ORDER BY id").fetchall()]

    def get_gl_mapping(self, service_category: str | None) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            if service_category:
                row = conn.execute(
                    "SELECT * FROM gl_mappings WHERE LOWER(service_category) = LOWER(?)",
                    (service_category.strip(),),
                ).fetchone()
                if row:
                    return dict(row)
            row = conn.execute("SELECT * FROM gl_mappings ORDER BY id LIMIT 1").fetchone()
            return dict(row) if row else None

    def list_gl_mappings(self) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            return [dict(r) for r in conn.execute("SELECT * FROM gl_mappings ORDER BY id").fetchall()]


class BatchRepository:
    """Track batch file uploads and per-batch counts."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(self, total_files: int, batch_id: str | None = None) -> str:
        bid = batch_id or f"BATCH-{uuid.uuid4().hex[:10].upper()}"
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO invoice_batches (batch_id, total_files, processed_count, failed_count, status, created_at)
                VALUES (?, ?, 0, 0, 'PROCESSING', ?)
                """,
                (bid, total_files, utc_now()),
            )
        return bid

    def finish(self, batch_id: str, processed_count: int, failed_count: int) -> None:
        status = "COMPLETED" if failed_count == 0 else "COMPLETED_WITH_ERRORS"
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE invoice_batches
                SET processed_count = ?, failed_count = ?, status = ?
                WHERE batch_id = ?
                """,
                (processed_count, failed_count, status, batch_id),
            )

    def get(self, batch_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM invoice_batches WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            return dict(row) if row else None

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM invoice_batches ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]


class InvoiceRepository:
    """Persist processed invoice cases, duplicate lookups, and cumulative WO billing."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def save_record(self, record: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        case_id = record.get("case_id") or f"CASE-{uuid.uuid4().hex[:10].upper()}"
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO invoice_records (
                    case_id, batch_id, filename, file_hash, invoice_number, invoice_date,
                    supplier_name, wo_number, wo_version_used, currency, invoice_amount,
                    approved_amount, payment_amount_requested, extraction_confidence,
                    extraction_needs_review, workflow_state, classification,
                    classification_rationale, processing_status, error_message,
                    extraction_json, comparison_json, semantic_json, payment_request_json,
                    human_override_by, human_override_reason, report_path, email_status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    record.get("batch_id"),
                    record["filename"],
                    record["file_hash"],
                    record.get("invoice_number"),
                    record.get("invoice_date"),
                    record.get("supplier_name"),
                    record.get("wo_number"),
                    record.get("wo_version_used"),
                    record.get("currency"),
                    record.get("invoice_amount"),
                    record.get("approved_amount"),
                    record.get("payment_amount_requested"),
                    record.get("extraction_confidence"),
                    1 if record.get("extraction_needs_review", True) else 0,
                    record["workflow_state"],
                    record["classification"],
                    record["classification_rationale"],
                    record["processing_status"],
                    record.get("error_message"),
                    json.dumps(record.get("extraction_json"), ensure_ascii=False)
                    if record.get("extraction_json") is not None
                    else None,
                    json.dumps(record.get("comparison_json"), ensure_ascii=False)
                    if record.get("comparison_json") is not None
                    else None,
                    json.dumps(record.get("semantic_json"), ensure_ascii=False)
                    if record.get("semantic_json") is not None
                    else None,
                    json.dumps(record.get("payment_request_json"), ensure_ascii=False)
                    if record.get("payment_request_json") is not None
                    else None,
                    record.get("human_override_by"),
                    record.get("human_override_reason"),
                    record.get("report_path"),
                    record.get("email_status", "NOT_GENERATED"),
                    record.get("created_at") or now,
                    now,
                ),
            )
        return self.get_by_case_id(case_id)  # type: ignore[return-value]

    def _hydrate(self, row: Any) -> dict[str, Any]:
        d = dict(row)
        d["extraction_needs_review"] = bool(d["extraction_needs_review"])
        for col in ("extraction_json", "comparison_json", "semantic_json", "payment_request_json"):
            if d.get(col):
                try:
                    d[col] = json.loads(d[col])
                except json.JSONDecodeError:
                    pass
        return d

    def get_by_case_id(self, case_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM invoice_records WHERE case_id = ?", (case_id,)
            ).fetchone()
            return self._hydrate(row) if row else None

    def get_by_file_hash(self, file_hash: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM invoice_records WHERE file_hash = ? ORDER BY created_at ASC LIMIT 1",
                (file_hash,),
            ).fetchone()
            return self._hydrate(row) if row else None

    def find_cases_by_wo(self, wo_number: str) -> list[dict[str, Any]]:
        norm_target = "".join(ch for ch in wo_number.upper() if ch.isalnum())
        if not norm_target:
            return []
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM invoice_records WHERE wo_number IS NOT NULL ORDER BY created_at ASC"
            ).fetchall()
            matched = []
            for r in rows:
                cand = str(r["wo_number"] or "")
                if "".join(ch for ch in cand.upper() if ch.isalnum()) == norm_target:
                    matched.append(self._hydrate(r))
            return matched

    def delete_case(self, case_id: str) -> bool:
        with self.db.connection() as conn:
            cur = conn.execute("DELETE FROM invoice_records WHERE case_id = ?", (case_id,))
            return cur.rowcount > 0

    def list_records(
        self,
        batch_id: str | None = None,
        workflow_state: str | None = None,
        classification: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM invoice_records WHERE 1=1"
        params: list[Any] = []
        if batch_id:
            query += " AND batch_id = ?"
            params.append(batch_id)
        if workflow_state and workflow_state != "ALL":
            query += " AND workflow_state = ?"
            params.append(workflow_state)
        if classification and classification != "ALL":
            query += " AND classification = ?"
            params.append(classification)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self.db.connection() as conn:
            return [self._hydrate(r) for r in conn.execute(query, params).fetchall()]

    def find_duplicates(
        self,
        file_hash: str,
        invoice_number: str | None,
        supplier_name: str | None,
        wo_number: str | None,
        exclude_case_id: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Find prior records matching SHA-256 hash, invoice number, vendor+invoice, or same WO."""
        with self.db.connection() as conn:
            excl_clause = " AND case_id != ?" if exclude_case_id else ""
            excl_param = [exclude_case_id] if exclude_case_id else []

            hash_rows = conn.execute(
                f"SELECT case_id, invoice_number, supplier_name, filename, created_at "
                f"FROM invoice_records WHERE file_hash = ? AND processing_status != 'FAILED'{excl_clause}",
                [file_hash, *excl_param],
            ).fetchall()

            inv_rows = []
            if invoice_number:
                inv_rows = conn.execute(
                    f"SELECT case_id, invoice_number, supplier_name, wo_number, invoice_amount, created_at "
                    f"FROM invoice_records WHERE LOWER(invoice_number) = LOWER(?){excl_clause}",
                    [invoice_number.strip(), *excl_param],
                ).fetchall()

            vendor_inv_rows = []
            if invoice_number and supplier_name:
                vendor_inv_rows = conn.execute(
                    f"SELECT case_id, invoice_number, supplier_name, created_at "
                    f"FROM invoice_records WHERE LOWER(invoice_number) = LOWER(?) "
                    f"AND LOWER(supplier_name) = LOWER(?){excl_clause}",
                    [invoice_number.strip(), supplier_name.strip(), *excl_param],
                ).fetchall()

            wo_rows = []
            if wo_number:
                wo_rows = conn.execute(
                    f"SELECT case_id, invoice_number, supplier_name, invoice_amount, workflow_state, created_at "
                    f"FROM invoice_records WHERE UPPER(wo_number) = UPPER(?) "
                    f"AND workflow_state != 'REJECT'{excl_clause}",
                    [wo_number.strip(), *excl_param],
                ).fetchall()

            return {
                "hash_matches": [dict(r) for r in hash_rows],
                "invoice_number_matches": [dict(r) for r in inv_rows],
                "vendor_invoice_matches": [dict(r) for r in vendor_inv_rows],
                "prior_wo_invoices": [dict(r) for r in wo_rows],
            }

    def get_cumulative_billed_for_wo(
        self, wo_number: str, exclude_case_id: str | None = None
    ) -> Decimal:
        with self.db.connection() as conn:
            query = (
                "SELECT invoice_amount FROM invoice_records "
                "WHERE UPPER(wo_number) = UPPER(?) AND workflow_state != 'REJECT' "
                "AND invoice_amount IS NOT NULL"
            )
            params: list[Any] = [wo_number.strip()]
            if exclude_case_id:
                query += " AND case_id != ?"
                params.append(exclude_case_id)
            rows = conn.execute(query, params).fetchall()
            total = Decimal("0.00")
            for r in rows:
                try:
                    total += Decimal(str(r["invoice_amount"]))
                except Exception:
                    continue
            return total

    def update_override(
        self,
        case_id: str,
        workflow_state: str,
        classification: str,
        rationale: str,
        actor: str,
        reason: str,
    ) -> dict[str, Any] | None:
        existing = self.get_by_case_id(case_id)
        if not existing:
            return None
        pay_req = existing.get("payment_request_json")
        if isinstance(pay_req, dict):
            pay_req["validation_status"] = workflow_state
            pay_req["classification"] = classification
            pay_req["human_override"] = {"by": actor, "reason": reason, "at": utc_now()}
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE invoice_records
                SET workflow_state = ?, classification = ?, classification_rationale = ?,
                    payment_request_json = ?, human_override_by = ?, human_override_reason = ?,
                    updated_at = ?
                WHERE case_id = ?
                """,
                (
                    workflow_state,
                    classification,
                    rationale,
                    json.dumps(pay_req, ensure_ascii=False) if pay_req is not None else None,
                    actor,
                    reason,
                    utc_now(),
                    case_id,
                ),
            )
        return self.get_by_case_id(case_id)

    def update_email_status(self, case_id: str, email_status: str) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE invoice_records SET email_status = ?, updated_at = ? WHERE case_id = ?",
                (email_status, utc_now(), case_id),
            )

    def update_report_path(self, case_id: str, report_path: str) -> None:
        with self.db.connection() as conn:
            conn.execute(
                "UPDATE invoice_records SET report_path = ?, updated_at = ? WHERE case_id = ?",
                (report_path, utc_now(), case_id),
            )


class SapRepository:
    """Persistence for simulated SAP payment-request submissions."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def submit_request(
        self,
        case_id: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        sap_id = f"SAP-PAY-{uuid.uuid4().hex[:8].upper()}"
        now = utc_now()
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO sap_payment_requests (
                    sap_request_id, case_id, wo_number, invoice_number, supplier_id,
                    amount, currency, payload_json, status, submitted_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'SUBMITTED_MOCK', ?)
                """,
                (
                    sap_id,
                    case_id,
                    payload.get("work_order_number"),
                    payload.get("invoice_number"),
                    payload.get("supplier_id"),
                    str(payload.get("payment_amount_requested") or "0.00"),
                    payload.get("currency") or "USD",
                    json.dumps(payload, ensure_ascii=False),
                    now,
                ),
            )
        return self.get_by_id(sap_id)  # type: ignore[return-value]

    def get_by_id(self, sap_request_id: str) -> dict[str, Any] | None:
        with self.db.connection() as conn:
            row = conn.execute(
                "SELECT * FROM sap_payment_requests WHERE sap_request_id = ?",
                (sap_request_id,),
            ).fetchone()
            if not row:
                return None
            d = dict(row)
            d["payload"] = json.loads(d.pop("payload_json"))
            return d

    def list_all(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM sap_payment_requests ORDER BY submitted_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["payload"] = json.loads(d.pop("payload_json"))
                out.append(d)
            return out


class EmailLogRepository:
    """Persist email drafts, preview records, and sent notifications."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def create(self, entry: dict[str, Any]) -> dict[str, Any]:
        now = utc_now()
        with self.db.connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO email_logs (
                    case_id, wo_number, invoice_number, classification,
                    recipient, cc, subject, body, template_name,
                    provider, status, error_message, sent_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.get("case_id"),
                    entry.get("wo_number"),
                    entry.get("invoice_number"),
                    entry.get("classification"),
                    entry["recipient"],
                    entry.get("cc"),
                    entry["subject"],
                    entry["body"],
                    entry["template_name"],
                    entry.get("provider", "mock_mailbox"),
                    entry.get("status", "PREVIEW"),
                    entry.get("error_message"),
                    entry.get("sent_at"),
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM email_logs WHERE id = ?", (cur.lastrowid,)).fetchone()
            return dict(row)

    def mark_sent(
        self, email_id: int, status: str, provider: str, error_message: str | None = None
    ) -> dict[str, Any] | None:
        now = utc_now() if status in {"SENT", "SENT_MOCK"} else None
        with self.db.connection() as conn:
            conn.execute(
                """
                UPDATE email_logs
                SET status = ?, provider = ?, error_message = ?, sent_at = COALESCE(?, sent_at)
                WHERE id = ?
                """,
                (status, provider, error_message, now, email_id),
            )
            row = conn.execute("SELECT * FROM email_logs WHERE id = ?", (email_id,)).fetchone()
            return dict(row) if row else None

    def list_logs(self, case_id: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        query = "SELECT * FROM email_logs"
        params: list[Any] = []
        if case_id:
            query += " WHERE case_id = ?"
            params.append(case_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.db.connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]


class AuditRepository:
    """Append-only audit trail for every extraction, comparison, override, report, and email."""

    def __init__(self, db: DatabaseManager):
        self.db = db

    def log(
        self,
        entity_type: str,
        entity_id: str,
        action: str,
        actor: str = "system",
        details: dict[str, Any] | None = None,
        case_id: str | None = None,
    ) -> None:
        with self.db.connection() as conn:
            conn.execute(
                """
                INSERT INTO audit_logs (
                    case_id, entity_type, entity_id, action, actor, details_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    case_id,
                    entity_type,
                    entity_id,
                    action,
                    actor,
                    json.dumps(details or {}, ensure_ascii=False),
                    utc_now(),
                ),
            )

    def list_logs(
        self, case_id: str | None = None, entity_type: str | None = None, limit: int = 300
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM audit_logs WHERE 1=1"
        params: list[Any] = []
        if case_id:
            query += " AND case_id = ?"
            params.append(case_id)
        if entity_type and entity_type != "ALL":
            query += " AND entity_type = ?"
            params.append(entity_type)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self.db.connection() as conn:
            rows = conn.execute(query, params).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out


def seed_sample_data(db: DatabaseManager) -> None:
    """Initialize schema and populate synthetic UC05 reference master data (no pre-seeded Work Orders)."""
    init_schema(db)
    now = utc_now()

    with db.connection() as conn:
        existing_contacts = conn.execute("SELECT COUNT(*) AS cnt FROM contacts").fetchone()["cnt"]
        if existing_contacts > 0:
            return

        suppliers = [
            (
                "SUP-1001",
                "Northstar Facilities LLC",
                "billing@northstar-facilities.example.com",
                "TIN-99-001001",
                "Net 30",
                "4412",
                "SYNTH001",
                "ACTIVE",
                now,
            ),
            (
                "SUP-1002",
                "Apex HVAC & Mechanical Inc",
                "ap-invoices@apex-hvac.example.com",
                "TIN-99-001002",
                "Net 30",
                "8821",
                "SYNTH002",
                "ACTIVE",
                now,
            ),
            (
                "SUP-1003",
                "Summit Security Systems Corp",
                "accounts@summit-security.example.com",
                "TIN-99-001003",
                "Net 45",
                "3190",
                "SYNTH003",
                "ACTIVE",
                now,
            ),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO suppliers (
                supplier_id, vendor_name, vendor_email, tax_id, payment_terms,
                bank_account_last4, bank_routing_code, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            suppliers,
        )

        contracts = [
            (
                "CNT-2026-FAC-01",
                "SUP-1001",
                "Vault & Lock Maintenance",
                "USD",
                "2026-01-01",
                "2026-12-31",
                "25000.00",
                "Net 30",
                "0.00",
                "2.00",
                "ACTIVE",
            ),
            (
                "CNT-2026-HVAC-02",
                "SUP-1002",
                "HVAC Maintenance",
                "USD",
                "2026-01-01",
                "2026-12-31",
                "50000.00",
                "Net 30",
                "8.00",
                "2.00",
                "ACTIVE",
            ),
            (
                "CNT-2026-SEC-03",
                "SUP-1003",
                "Security Access Control",
                "USD",
                "2026-01-01",
                "2026-12-31",
                "30000.00",
                "Net 45",
                "0.00",
                "2.00",
                "ACTIVE",
            ),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO contracts (
                contract_ref, supplier_id, service_category, currency, valid_from,
                valid_to, max_limit, payment_terms, tax_rate_pct, permitted_variance_pct, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            contracts,
        )

        rate_cards = [
            ("CNT-2026-FAC-01", "FAC-LOCK-01", "Safe-deposit lock maintenance", "unit", "100.00", "USD"),
            ("CNT-2026-FAC-01", "FAC-VAULT-02", "Vault maintenance services", "unit", "100.00", "USD"),
            ("CNT-2026-HVAC-02", "HVAC-PM-01", "Quarterly chiller inspection", "visit", "300.00", "USD"),
            ("CNT-2026-HVAC-02", "HVAC-FILT-02", "HEPA filter replacement", "unit", "75.00", "USD"),
            ("CNT-2026-SEC-03", "SEC-BADGE-01", "Branch badge reader calibration", "unit", "150.00", "USD"),
        ]
        conn.executemany(
            """
            INSERT INTO rate_cards (contract_ref, service_code, description, unit, unit_price, currency)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rate_cards,
        )

        contacts = [
            ("Facilities Coordinator", "Maya Patel", "facilities-coord@example.com", "Corporate Real Estate"),
            ("Vendor Management Specialist", "Liam Brooks", "vendor-mgmt@example.com", "Procurement"),
            ("Accounts Payable Reviewer", "Elena Carter", "ap-review@example.com", "Accounts Payable"),
            ("Procurement Officer", "Noah Bennett", "procurement@example.com", "Sourcing & Contracts"),
            ("Site Facilities Manager", "Jordan Lee", "site-facilities@example.com", "Branch Operations"),
            ("Tax & AP Compliance", "Priya Nair", "tax-compliance@example.com", "Finance Tax"),
            ("Accounts Payable Fraud & Audit", "Marcus Grant", "ap-audit@example.com", "Internal Controls"),
            ("Accounts Payable Specialist", "Hannah Kim", "ap-payments@example.com", "Accounts Payable"),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO contacts (role, name, email, department)
            VALUES (?, ?, ?, ?)
            """,
            contacts,
        )

        gl_mappings = [
            ("Vault & Lock Maintenance", "AU-4100", "612400-FAC-MAINT", "CC-RIVERSIDE-01", "5000.00", "Facilities Manager", "Jordan Lee"),
            ("HVAC Maintenance", "AU-4200", "612500-HVAC-OPS", "CC-NORTH-02", "10000.00", "Regional Ops Director", "Dana Foster"),
            ("Security Access Control", "AU-4300", "612800-SEC-SYS", "CC-METRO-03", "7500.00", "Physical Security Lead", "Alex Rivera"),
            ("Facilities Maintenance", "AU-4000", "612000-GEN-FAC", "CC-CORP-00", "5000.00", "Facilities Manager", "Jordan Lee"),
        ]
        conn.executemany(
            """
            INSERT OR IGNORE INTO gl_mappings (
                service_category, accounting_unit, gl_account, cost_center,
                approval_threshold, approver_role, approver_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            gl_mappings,
        )


def reset_all_data(db: DatabaseManager, output_dir: Any = None) -> dict[str, int]:
    """Delete all processed invoices, Work Orders, batches, SAP payloads, email logs, and audit logs."""
    tables = [
        "sap_payment_requests",
        "email_logs",
        "audit_logs",
        "invoice_records",
        "invoice_batches",
        "work_order_items",
        "work_order_versions",
        "work_orders",
    ]
    deleted_counts: dict[str, int] = {}
    with db.connection() as conn:
        for tbl in tables:
            cur = conn.execute(f"DELETE FROM {tbl}")
            deleted_counts[tbl] = cur.rowcount

    if output_dir is not None:
        from pathlib import Path

        out_path = Path(output_dir)
        if out_path.is_dir():
            removed_reports = 0
            for xlsx in out_path.glob("*.xlsx"):
                xlsx.unlink(missing_ok=True)
                removed_reports += 1
            deleted_counts["excel_reports"] = removed_reports

    return deleted_counts
