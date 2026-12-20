"""Unit tests for document status lifecycle and file validation rules."""

import io
import zipfile

import pytest

from app.core.document_status import DocumentStatus, validate_status_transition
from app.core.exceptions import InvalidFileError, UnsupportedMediaTypeError
from app.core.supported_formats import get_supported_format
from app.services.file_validation_service import (
    extract_validated_format,
    sanitize_original_filename,
    validate_file_content,
)


def make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Build an in-memory ZIP archive with the specified entries."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_document_status_valid_and_invalid_transitions() -> None:
    """Status lifecycle enforces allowed transitions and rejects invalid jumps."""
    s = validate_status_transition(DocumentStatus.UPLOADED, DocumentStatus.VALIDATING)
    assert s == DocumentStatus.VALIDATING
    s = validate_status_transition(s, DocumentStatus.PENDING_PROCESSING)
    assert s == DocumentStatus.PENDING_PROCESSING
    s = validate_status_transition(s, DocumentStatus.PROCESSING)
    assert s == DocumentStatus.PROCESSING
    assert validate_status_transition(s, DocumentStatus.COMPLETED) == DocumentStatus.COMPLETED
    assert validate_status_transition(s, DocumentStatus.FAILED) == DocumentStatus.FAILED

    with pytest.raises(ValueError, match="Invalid document status transition"):
        validate_status_transition(DocumentStatus.UPLOADED, DocumentStatus.COMPLETED)

    with pytest.raises(ValueError, match="Invalid document status transition"):
        validate_status_transition(DocumentStatus.COMPLETED, DocumentStatus.FAILED)

    with pytest.raises(ValueError, match="Invalid document status transition"):
        validate_status_transition(DocumentStatus.FAILED, DocumentStatus.PENDING_PROCESSING)


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", "../secret.pdf", "dir/file.pdf", "dir\\file.pdf", "bad\x00.pdf"],
)
def test_sanitize_original_filename_rejects_traversal_and_invalid(bad_name: str) -> None:
    """Path traversal characters and blank filenames must be rejected."""
    with pytest.raises(InvalidFileError):
        sanitize_original_filename(bad_name)


def test_extract_validated_format_handles_case_and_double_extensions() -> None:
    """Final extension is normalized and misleading double extensions are rejected."""
    ext, fmt = extract_validated_format("REPORT.PDF")
    assert ext == ".pdf"
    assert fmt.format_id == "pdf"

    with pytest.raises(UnsupportedMediaTypeError):
        extract_validated_format("no_extension")

    with pytest.raises(UnsupportedMediaTypeError):
        extract_validated_format("invoice.pdf.exe")


def test_validate_file_content_rejects_mismatches_and_malformed_files(tmp_path) -> None:
    """Actual content validation rejects wrong signatures, corrupt archives, and binary text."""
    # Wrong content for .pdf
    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 24)
    with pytest.raises(InvalidFileError):
        validate_file_content(fake_pdf, get_supported_format(".pdf"))  # type: ignore[arg-type]

    # Truncated PDF missing %%EOF
    trunc_pdf = tmp_path / "trunc.pdf"
    trunc_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n")
    with pytest.raises(InvalidFileError):
        validate_file_content(trunc_pdf, get_supported_format(".pdf"))  # type: ignore[arg-type]

    # Arbitrary ZIP disguised as .docx
    plain_zip = tmp_path / "plain.docx"
    plain_zip.write_bytes(make_zip_bytes({"hello.txt": b"not a docx"}))
    with pytest.raises(InvalidFileError):
        validate_file_content(plain_zip, get_supported_format(".docx"))  # type: ignore[arg-type]

    # Corrupt ZIP as .xlsx
    bad_xlsx = tmp_path / "bad.xlsx"
    bad_xlsx.write_bytes(b"not a zip archive")
    with pytest.raises(InvalidFileError):
        validate_file_content(bad_xlsx, get_supported_format(".xlsx"))  # type: ignore[arg-type]

    # Invalid UTF-8 in .txt
    bad_txt = tmp_path / "bad.txt"
    bad_txt.write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(InvalidFileError):
        validate_file_content(bad_txt, get_supported_format(".txt"))  # type: ignore[arg-type]

    # Binary NUL byte in .csv
    bin_csv = tmp_path / "bin.csv"
    bin_csv.write_bytes(b"a,b\n1,\x002\n")
    with pytest.raises(InvalidFileError):
        validate_file_content(bin_csv, get_supported_format(".csv"))  # type: ignore[arg-type]
