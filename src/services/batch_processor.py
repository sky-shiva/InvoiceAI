"""Batch and ZIP invoice ingestion service reusing InvoiceExtractor."""

from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from config.settings import Settings, get_settings
from extractor import InvoiceExtractor, read_pdf_text

logger = logging.getLogger(__name__)

MAX_ZIP_FILES = 100
MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MB safety cap


def compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


@dataclass
class ExtractedUploadItem:
    filename: str
    relative_path: str
    pdf_bytes: bytes | None
    file_hash: str
    error: str | None = None


def safe_unpack_uploads(files: list[tuple[str, bytes]]) -> list[ExtractedUploadItem]:
    """
    Accept raw uploaded PDFs or ZIP archives (including nested folders).
    Safely prevents zip-slip traversal, handles corrupt archives, and isolates invalid files.
    """
    items: list[ExtractedUploadItem] = []

    for orig_name, raw_bytes in files:
        lower = orig_name.lower()
        if not raw_bytes:
            items.append(
                ExtractedUploadItem(
                    filename=Path(orig_name).name,
                    relative_path=orig_name,
                    pdf_bytes=None,
                    file_hash=compute_sha256(b""),
                    error="Uploaded file is empty (0 bytes).",
                )
            )
            continue

        if lower.endswith(".pdf"):
            items.append(
                ExtractedUploadItem(
                    filename=Path(orig_name).name,
                    relative_path=orig_name,
                    pdf_bytes=raw_bytes,
                    file_hash=compute_sha256(raw_bytes),
                )
            )
            continue

        if lower.endswith(".zip"):
            try:
                with tempfile.TemporaryDirectory() as tmpdir:
                    zip_path = Path(tmpdir) / "upload.zip"
                    zip_path.write_bytes(raw_bytes)

                    with zipfile.ZipFile(zip_path, "r") as zf:
                        infos = zf.infolist()
                        if len(infos) > MAX_ZIP_FILES:
                            items.append(
                                ExtractedUploadItem(
                                    filename=orig_name,
                                    relative_path=orig_name,
                                    pdf_bytes=None,
                                    file_hash=compute_sha256(raw_bytes),
                                    error=f"ZIP exceeds maximum allowed entry count ({MAX_ZIP_FILES}).",
                                )
                            )
                            continue

                        total_uncompressed = 0
                        pdf_count = 0
                        for info in infos:
                            if info.is_dir():
                                continue
                            # Zip-slip guard
                            target_rel = Path(info.filename)
                            if target_rel.is_absolute() or ".." in target_rel.parts:
                                items.append(
                                    ExtractedUploadItem(
                                        filename=target_rel.name or info.filename,
                                        relative_path=f"{orig_name}/{info.filename}",
                                        pdf_bytes=None,
                                        file_hash=compute_sha256(info.filename.encode("utf-8")),
                                        error="Unsafe path traversal detected in ZIP archive entry.",
                                    )
                                )
                                continue

                            total_uncompressed += info.file_size
                            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                                items.append(
                                    ExtractedUploadItem(
                                        filename=target_rel.name,
                                        relative_path=f"{orig_name}/{info.filename}",
                                        pdf_bytes=None,
                                        file_hash=compute_sha256(raw_bytes),
                                        error="ZIP uncompressed size exceeds 200 MB safety limit.",
                                    )
                                )
                                break

                            if target_rel.name.startswith(".") or target_rel.name.startswith("__MACOSX"):
                                continue

                            if target_rel.suffix.lower() != ".pdf":
                                continue

                            pdf_count += 1
                            try:
                                content = zf.read(info)
                                items.append(
                                    ExtractedUploadItem(
                                        filename=target_rel.name,
                                        relative_path=f"{orig_name}/{info.filename}",
                                        pdf_bytes=content if content else None,
                                        file_hash=compute_sha256(content),
                                        error=None if content else "PDF inside ZIP is empty.",
                                    )
                                )
                            except Exception as exc:  # noqa: BLE001
                                items.append(
                                    ExtractedUploadItem(
                                        filename=target_rel.name,
                                        relative_path=f"{orig_name}/{info.filename}",
                                        pdf_bytes=None,
                                        file_hash=compute_sha256(info.filename.encode("utf-8")),
                                        error=f"Failed to read ZIP member: {exc}",
                                    )
                                )

                        if pdf_count == 0 and not any(
                            i.relative_path.startswith(orig_name) for i in items
                        ):
                            items.append(
                                ExtractedUploadItem(
                                    filename=orig_name,
                                    relative_path=orig_name,
                                    pdf_bytes=None,
                                    file_hash=compute_sha256(raw_bytes),
                                    error="ZIP archive contained no PDF files.",
                                )
                            )
            except zipfile.BadZipFile as exc:
                items.append(
                    ExtractedUploadItem(
                        filename=orig_name,
                        relative_path=orig_name,
                        pdf_bytes=None,
                        file_hash=compute_sha256(raw_bytes),
                        error=f"Corrupt or invalid ZIP archive: {exc}",
                    )
                )
            continue

        items.append(
            ExtractedUploadItem(
                filename=Path(orig_name).name,
                relative_path=orig_name,
                pdf_bytes=None,
                file_hash=compute_sha256(raw_bytes),
                error=f"Unsupported file type '{Path(orig_name).suffix}'. Only .pdf and .zip are supported.",
            )
        )

    return items


class ExtractorAdapter:
    """Lazy wrapper around the existing InvoiceExtractor class without modifying extractor.py."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self._extractor: InvoiceExtractor | None = None

    def _get_extractor(self) -> InvoiceExtractor:
        if self._extractor is None:
            self._extractor = InvoiceExtractor(
                model=self.settings.ollama_model,
                host=self.settings.ollama_host,
            )
        return self._extractor

    def extract_pdf_bytes(
        self,
        filename: str,
        pdf_bytes: bytes,
        verbose: bool = True,
        force: bool = False,
    ) -> dict[str, Any]:
        suffix = Path(filename).suffix or ".pdf"
        tmp_dir = Path(tempfile.mkdtemp(prefix="smartinv_"))
        tmp_path = tmp_dir / f"invoice{suffix}"
        try:
            tmp_path.write_bytes(pdf_bytes)
            extractor = self._get_extractor()
            result = extractor.extract(tmp_path, verbose=verbose, force=force)
            try:
                doc_text, _ = read_pdf_text(tmp_path)
                result["document_text"] = doc_text
            except Exception:  # noqa: BLE001
                pass
            return result
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


ExtractorFn = Callable[[str, bytes], dict[str, Any]]
