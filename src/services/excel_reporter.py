"""Mandatory 6-column XLSX report generator using openpyxl."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from config.settings import get_settings

REQUIRED_HEADERS = [
    "WO#",
    "Description",
    "Completion Notes",
    "Classification",
    "Classification rationale",
    "Payment Request(JSON)",
]

COLUMN_WIDTHS = {
    1: 18,  # WO#
    2: 40,  # Description
    3: 40,  # Completion Notes
    4: 30,  # Classification
    5: 55,  # Classification rationale
    6: 70,  # Payment Request(JSON)
}


def _extract_description(record: dict[str, Any], wo: dict[str, Any] | None) -> str:
    if wo and wo.get("description"):
        return str(wo["description"])
    ext = record.get("extraction_json") or {}
    fields = ext.get("fields") or {}
    if isinstance(fields.get("description"), dict) and fields["description"].get("value"):
        return str(fields["description"]["value"])
    descs = [str(it.get("description")) for it in (ext.get("line_items") or []) if it.get("description")]
    return "; ".join(descs) if descs else "Unavailable"


def _extract_completion_notes(record: dict[str, Any], wo: dict[str, Any] | None) -> str:
    if wo and wo.get("completion_notes"):
        return str(wo["completion_notes"])
    ext = record.get("extraction_json") or {}
    fields = ext.get("fields") or {}
    for key in ("completion_notes", "notes", "service_record"):
        entry = fields.get(key)
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"])
    return "No completion notes available"


def generate_excel_report(
    records: list[dict[str, Any]],
    work_orders_by_num: dict[str, dict[str, Any]] | None = None,
    output_dir: Path | str | None = None,
    filename: str | None = None,
) -> Path:
    """
    Generate the mandatory 6-column Excel workbook:
    WO# | Description | Completion Notes | Classification | Classification rationale | Payment Request(JSON)
    """
    settings = get_settings()
    out_folder = Path(output_dir) if output_dir else settings.output_dir
    out_folder.mkdir(parents=True, exist_ok=True)

    if not filename:
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"smartinvoice_verification_report_{ts}.xlsx"
    if not filename.lower().endswith(".xlsx"):
        filename += ".xlsx"

    target_path = out_folder / filename
    wo_lookup = work_orders_by_num or {}

    wb = Workbook()
    ws = wb.active
    ws.title = "Verification Report"

    header_fill = PatternFill(start_color="1B365D", end_color="1B365D", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10)
    alt_fill = PatternFill(start_color="F5F7FA", end_color="F5F7FA", fill_type="solid")

    # Write exact 6 headers
    ws.append(REQUIRED_HEADERS)
    for col_idx in range(1, 7):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 28

    # Deduplicate by case_id preserving order
    seen_ids: set[str] = set()
    unique_records: list[dict[str, Any]] = []
    for r in records:
        cid = str(r.get("case_id") or "")
        if cid and cid in seen_ids:
            continue
        if cid:
            seen_ids.add(cid)
        unique_records.append(r)

    # Write rows
    for row_idx, rec in enumerate(unique_records, start=2):
        wo_num = rec.get("wo_number")
        wo = wo_lookup.get(wo_num.upper()) if isinstance(wo_num, str) else None

        pay_req = rec.get("payment_request_json")
        if isinstance(pay_req, str):
            # Ensure it parses cleanly as JSON before re-serializing
            pay_req_obj = json.loads(pay_req)
        elif isinstance(pay_req, dict):
            pay_req_obj = pay_req
        else:
            is_pass = rec.get("workflow_state") == "AUTO_APPROVE"
            pay_req_obj = {
                "sap_payment_generated": is_pass,
                "classification": rec.get("classification"),
                "validation_status": rec.get("workflow_state"),
                "case_id": rec.get("case_id"),
                "invoice_number": rec.get("invoice_number"),
                "work_order_number": wo_num,
                "payment_amount_requested": rec.get("payment_amount_requested") if is_pass else None,
                "flags": [],
            }

        pay_json_str = json.dumps(pay_req_obj, ensure_ascii=False)

        row_values = [
            wo_num or "MISSING",
            _extract_description(rec, wo),
            _extract_completion_notes(rec, wo),
            rec.get("classification") or "Low Extraction Confidence",
            rec.get("classification_rationale") or "",
            pay_json_str,
        ]
        ws.append(row_values)

        for col_idx in range(1, 7):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            if row_idx % 2 == 1:
                cell.fill = alt_fill

        # Estimate comfortable row height for wrapped JSON/rationale
        max_lines = max(
            len(str(row_values[4])) // 50 + 1,
            len(pay_json_str) // 65 + 1,
            3,
        )
        ws.row_dimensions[row_idx].height = min(max_lines * 15, 220)

    # Set column widths, freeze header, and apply auto-filter
    for col_idx, width in COLUMN_WIDTHS.items():
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    ws.freeze_panes = "A2"
    last_row = max(len(unique_records) + 1, 1)
    ws.auto_filter.ref = f"A1:F{last_row}"

    wb.save(str(target_path))
    return target_path
