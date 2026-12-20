"""Plain text (TXT) document extractor."""

from pathlib import Path
from typing import ClassVar

from app.extraction.base import BaseExtractor
from app.extraction.schemas import (
    ExtractedContent,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType, ExtractionInput

TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1")


def decode_text_bytes(file_path: Path) -> tuple[str, str, list[str], bool]:
    """Decode text bytes using common encodings, returning text, encoding, warnings, had_errors."""
    raw = file_path.read_bytes()
    if not raw:
        return "", "utf-8", [], False

    for idx, encoding in enumerate(TEXT_ENCODINGS):
        try:
            text = raw.decode(encoding)
            warnings: list[str] = []
            if idx > 1:
                warnings.append(f"File decoded using fallback encoding '{encoding}'.")
            return text, encoding, warnings, False
        except UnicodeDecodeError:
            continue

    text = raw.decode("utf-8", errors="replace")
    return (
        text,
        "utf-8",
        ["File contained invalid byte sequences; decoded with replacement characters."],
        True,
    )


class TxtExtractor(BaseExtractor):
    """Extracts ordered paragraphs and line ranges from plain text files."""

    name: ClassVar[str] = "txt_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.TXT})

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract paragraph segments with line-number ranges from a TXT file."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.TXT,
                status=ExtractionStatus.FAILED,
                metadata={"line_count": 0, "paragraph_count": 0},
                warnings=["TXT file is empty (0 bytes)."],
            )

        text, encoding, warnings, had_decode_errors = decode_text_bytes(extraction_input.file_path)
        lines = text.splitlines()
        segments: list[TextSegment] = []

        para_lines: list[str] = []
        para_start: int | None = None
        block_index = 0

        def _flush_paragraph(end_line: int) -> None:
            nonlocal block_index, para_lines, para_start
            if para_lines and para_start is not None:
                joined = "\n".join(para_lines).strip()
                if joined:
                    segments.append(
                        TextSegment(
                            text=joined,
                            location=SourceLocation(
                                line_start=para_start,
                                line_end=end_line,
                                block_index=block_index,
                            ),
                            segment_type="paragraph",
                        )
                    )
                    block_index += 1
            para_lines = []
            para_start = None

        for line_no, raw_line in enumerate(lines, start=1):
            if raw_line.strip() == "":
                _flush_paragraph(line_no - 1)
            else:
                if para_start is None:
                    para_start = line_no
                para_lines.append(raw_line.rstrip())

        _flush_paragraph(len(lines))

        metadata = {
            "encoding": encoding,
            "line_count": len(lines),
            "paragraph_count": len(segments),
        }

        if not segments:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.TXT,
                status=ExtractionStatus.FAILED,
                metadata=metadata,
                warnings=warnings + ["TXT file contains only whitespace."],
            )

        status = ExtractionStatus.PARTIAL if had_decode_errors else ExtractionStatus.SUCCESS
        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.TXT,
            status=status,
            content=ExtractedContent(segments=segments),
            metadata=metadata,
            warnings=warnings,
        )
