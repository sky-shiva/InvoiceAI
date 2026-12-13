"""Unit tests for deduplication, same-PDF in-place reprocessing, and safe ZIP/batch processing."""

from __future__ import annotations

import io
import zipfile

from src.db.repositories import InvoiceRepository
from src.services.batch_processor import safe_unpack_uploads
from src.services.pipeline import VerificationPipeline
from tests.conftest import make_extraction


def test_same_pdf_reupload_does_not_duplicate_and_different_pdf_same_inv_rejected(db, test_settings, policy):
    pipeline = VerificationPipeline(db=db, settings=test_settings, policy=policy)
    ext1 = make_extraction(invoice_number="INV-DUP-100", wo_ref="WO-800074")
    r1 = pipeline.process_extracted_json(ext1, "dup1.pdf", "same_sha256_hash")
    assert r1["workflow_state"] == "AUTO_APPROVE"
    assert r1["case_id"] == "INV-DUP-100"

    # Re-uploading exact same PDF updates in place: count remains 1, same case_id (no CASE-* UUIDs)
    r2 = pipeline.process_extracted_json(ext1, "dup1.pdf", "same_sha256_hash")
    assert r2["case_id"] == "INV-DUP-100"
    assert len(InvoiceRepository(db).list_records()) == 1

    # Different file hash claiming the same invoice_number -> Duplicate Invoice REJECT
    r3 = pipeline.process_extracted_json(ext1, "dup1_rescan.pdf", "different_sha256_hash")
    assert r3["workflow_state"] == "REJECT"
    assert r3["classification"] == "Duplicate Invoice"
    assert r3["comparison_json"]["duplicate_status"] == "INVOICE_DUPLICATE"
    assert len(InvoiceRepository(db).list_records()) == 2


def test_safe_zip_unpack_nested_and_zip_slip_and_corrupt():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("nested/folder/valid_invoice.pdf", b"%PDF-1.4 sample")
        zf.writestr("../../evil_traversal.pdf", b"%PDF-1.4 evil")
        zf.writestr("nested/readme.txt", b"ignored text file")

    unpacked = safe_unpack_uploads(
        [
            ("batch.zip", buf.getvalue()),
            ("corrupt.zip", b"not-a-valid-zip"),
            ("empty.pdf", b""),
        ]
    )

    valid = [u for u in unpacked if u.filename == "valid_invoice.pdf" and u.error is None]
    traversal = [u for u in unpacked if "evil_traversal.pdf" in u.filename]
    corrupt = [u for u in unpacked if u.filename == "corrupt.zip"]
    empty = [u for u in unpacked if u.filename == "empty.pdf"]

    assert len(valid) == 1
    assert len(traversal) == 1 and "traversal" in (traversal[0].error or "").lower()
    assert len(corrupt) == 1 and "corrupt" in (corrupt[0].error or "").lower()
    assert len(empty) == 1 and "empty" in (empty[0].error or "").lower()


def test_batch_isolates_failed_document_and_continues(db, test_settings, policy):
    def fake_extractor(filename: str, _raw: bytes):
        if "bad" in filename:
            raise ValueError("Corrupted PDF stream")
        return make_extraction(invoice_number="INV-BATCH-OK", wo_ref="WO-800074")

    pipeline = VerificationPipeline(
        db=db, settings=test_settings, policy=policy, extractor_fn=fake_extractor
    )
    outcome = pipeline.process_batch(
        [
            ("bad_invoice.pdf", b"%PDF-bad"),
            ("good_invoice.pdf", b"%PDF-good"),
        ],
        generate_report=True,
    )

    assert outcome["batch"]["processed_count"] == 1
    assert outcome["batch"]["failed_count"] == 1
    assert len(outcome["records"]) == 2
    assert outcome["report_path"] is not None
