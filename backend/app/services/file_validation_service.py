"""Dedicated file extension, size, and content-signature validation service."""

import csv
import hashlib
import os
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings, get_settings
from app.core.exceptions import InvalidFileError, PayloadTooLargeError, UnsupportedMediaTypeError
from app.core.supported_formats import SupportedFormat, get_supported_format

MAX_ZIP_UNCOMPRESSED_BYTES = 200 * 1024 * 1024  # 200 MiB zip-bomb guard


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    """Result of streaming and validating an uploaded file into a staged temp file."""

    original_filename: str
    extension: str
    supported_format: SupportedFormat
    verified_mime_type: str
    file_size_bytes: int
    checksum_sha256: str
    staged_path: Path


def sanitize_original_filename(raw_filename: str | None) -> str:
    """Validate and return a safe basename without path traversal characters."""
    if not raw_filename or not raw_filename.strip():
        raise InvalidFileError("Filename is required.")

    cleaned = raw_filename.strip()
    if "/" in cleaned or "\\" in cleaned or "\x00" in cleaned or ".." in Path(cleaned).parts:
        raise InvalidFileError("Filename contains invalid path characters.")

    basename = Path(cleaned).name
    if not basename or basename in {".", ".."}:
        raise InvalidFileError("Filename is invalid.")

    if len(basename) > 255:
        raise InvalidFileError("Filename exceeds maximum length of 255 characters.")

    return basename


def extract_validated_format(filename: str) -> tuple[str, SupportedFormat]:
    """Extract the final extension and resolve it against the Stage 1 registry."""
    suffix = Path(filename).suffix
    if not suffix:
        raise UnsupportedMediaTypeError("File must have a supported extension.")

    fmt = get_supported_format(suffix)
    if fmt is None:
        raise UnsupportedMediaTypeError(f"Unsupported file extension: {suffix.lower()}")

    return suffix.lower(), fmt


def _validate_pdf(file_path: Path) -> str:
    """Verify PDF header signature and basic EOF structure."""
    with file_path.open("rb") as fh:
        head = fh.read(1024)
        if b"%PDF-1." not in head:
            raise InvalidFileError("File content does not match PDF format.")
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        tail_offset = max(0, size - 2048)
        fh.seek(tail_offset)
        tail = fh.read(2048)
        if b"%%EOF" not in tail:
            raise InvalidFileError("PDF file appears truncated or malformed.")
    return "application/pdf"


def _validate_png(file_path: Path) -> str:
    """Verify PNG magic signature and IHDR chunk header."""
    with file_path.open("rb") as fh:
        header = fh.read(24)
    if len(header) < 24 or header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
        raise InvalidFileError("File content does not match PNG format.")
    return "image/png"


def _validate_jpeg(file_path: Path) -> str:
    """Verify JPEG SOI/EOI markers."""
    with file_path.open("rb") as fh:
        head = fh.read(4)
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size < 4:
            raise InvalidFileError("File content does not match JPEG format.")
        fh.seek(max(0, size - 2))
        tail = fh.read(2)
    if not head.startswith(b"\xff\xd8\xff") or tail != b"\xff\xd9":
        raise InvalidFileError("File content does not match JPEG format.")
    return "image/jpeg"


def _validate_ooxml_archive(
    file_path: Path,
    *,
    required_entry: str,
    format_name: str,
    mime_type: str,
) -> str:
    """Verify ZIP container and required Office Open XML structure."""
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            names = set(zf.namelist())
            if "[Content_Types].xml" not in names or required_entry not in names:
                raise InvalidFileError(
                    f"Archive structure does not match a valid {format_name} file."
                )
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > MAX_ZIP_UNCOMPRESSED_BYTES:
                raise InvalidFileError(f"{format_name} archive uncompressed size is too large.")
    except zipfile.BadZipFile as exc:
        raise InvalidFileError(f"Malformed {format_name} archive.") from exc
    return mime_type


def _validate_text_file(file_path: Path, *, mime_type: str, is_csv: bool = False) -> str:
    """Validate UTF-8 text encoding, reject binary content, and check basic CSV structure."""
    raw = file_path.read_bytes()
    if b"\x00" in raw:
        raise InvalidFileError("Binary content is not allowed in text-based files.")
    try:
        decoded = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InvalidFileError("File must be valid UTF-8 encoded text.") from exc

    if is_csv:
        try:
            rows = list(csv.reader(decoded.splitlines()))
        except csv.Error as exc:
            raise InvalidFileError("Malformed CSV content.") from exc
        if not rows or all(len(row) == 0 for row in rows):
            raise InvalidFileError("CSV file contains no readable rows.")

    return mime_type


def validate_file_content(file_path: Path, fmt: SupportedFormat) -> str:
    """Dispatch actual file-content validation based on the registered format."""
    if fmt.format_id == "pdf":
        return _validate_pdf(file_path)
    if fmt.format_id == "png":
        return _validate_png(file_path)
    if fmt.format_id in {"jpg", "jpeg"}:
        return _validate_jpeg(file_path)
    if fmt.format_id == "docx":
        return _validate_ooxml_archive(
            file_path,
            required_entry="word/document.xml",
            format_name="DOCX",
            mime_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        )
    if fmt.format_id == "xlsx":
        return _validate_ooxml_archive(
            file_path,
            required_entry="xl/workbook.xml",
            format_name="XLSX",
            mime_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    if fmt.format_id == "csv":
        return _validate_text_file(file_path, mime_type="text/csv", is_csv=True)
    if fmt.format_id == "markdown":
        return _validate_text_file(file_path, mime_type="text/markdown")
    if fmt.format_id == "txt":
        return _validate_text_file(file_path, mime_type="text/plain")
    raise UnsupportedMediaTypeError(f"Unsupported format: {fmt.display_name}")


class FileValidationService:
    """Streams uploads into a staged temp file and enforces size, extension, and content rules."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    async def stage_and_validate(self, upload_file: UploadFile) -> ValidatedUpload:
        """Stream UploadFile in chunks, enforce size limit, and validate content."""
        original_filename = sanitize_original_filename(upload_file.filename)
        extension, fmt = extract_validated_format(original_filename)

        fd, raw_tmp_path = tempfile.mkstemp(prefix="upload_stage_", suffix=extension)
        staged_path = Path(raw_tmp_path)
        hasher = hashlib.sha256()
        total_bytes = 0
        chunk_size = self._settings.UPLOAD_CHUNK_SIZE_BYTES
        max_bytes = self._settings.MAX_UPLOAD_SIZE_BYTES

        try:
            with os.fdopen(fd, "wb") as tmp_out:
                while True:
                    chunk = await upload_file.read(chunk_size)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise PayloadTooLargeError(
                            f"Uploaded file exceeds maximum allowed size of {max_bytes} bytes."
                        )
                    hasher.update(chunk)
                    tmp_out.write(chunk)

            if total_bytes == 0:
                raise InvalidFileError("Uploaded file is empty.")

            verified_mime = validate_file_content(staged_path, fmt)
        except Exception:
            staged_path.unlink(missing_ok=True)
            raise

        return ValidatedUpload(
            original_filename=original_filename,
            extension=extension,
            supported_format=fmt,
            verified_mime_type=verified_mime,
            file_size_bytes=total_bytes,
            checksum_sha256=hasher.hexdigest(),
            staged_path=staged_path,
        )
