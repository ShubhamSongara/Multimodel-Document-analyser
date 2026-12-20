"""DOCX document extractor using python-docx."""

from typing import ClassVar

from docx import Document as load_docx
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.logging import get_logger
from app.extraction.base import BaseExtractor
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType, ExtractionInput

logger = get_logger(__name__)


def _parse_heading_level(style_name: str | None) -> int | None:
    """Extract heading level 1..6 from a Word paragraph style name, if applicable."""
    if not style_name:
        return None
    lower = style_name.strip().lower()
    if lower == "title":
        return 1
    if lower.startswith("heading"):
        suffix = lower.removeprefix("heading").strip()
        if suffix.isdigit():
            level = int(suffix)
            if 1 <= level <= 6:
                return level
    return None


class DocxExtractor(BaseExtractor):
    """Extracts ordered paragraphs, headings, tables, and metadata from DOCX files."""

    name: ClassVar[str] = "docx_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.DOCX})

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Extract paragraphs, headings, and tables in document body order."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.DOCX,
                status=ExtractionStatus.FAILED,
                metadata={"paragraph_count": 0, "table_count": 0},
                warnings=["DOCX file is empty (0 bytes)."],
            )

        try:
            doc = load_docx(str(extraction_input.file_path))
        except Exception as exc:
            logger.warning(
                "Failed to open DOCX document_id=%s (%s).",
                extraction_input.document_id,
                exc.__class__.__name__,
            )
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.DOCX,
                status=ExtractionStatus.FAILED,
                metadata={"error_type": exc.__class__.__name__},
                warnings=["DOCX file is corrupted or unreadable."],
            )

        segments: list[TextSegment] = []
        tables: list[ExtractedTable] = []
        current_section: str | None = None
        block_index = 0
        heading_count = 0
        paragraph_count = 0

        for child in doc.element.body.iterchildren():
            if isinstance(child, CT_P):
                para = Paragraph(child, doc)
                text = para.text.strip()
                if not text:
                    continue

                style_name = para.style.name if para.style is not None else None
                heading_level = _parse_heading_level(style_name)
                if heading_level is not None:
                    current_section = text
                    heading_count += 1
                    segment_type = "heading"
                else:
                    segment_type = "paragraph"

                segments.append(
                    TextSegment(
                        text=text,
                        location=SourceLocation(
                            block_index=block_index,
                            section=current_section,
                            heading_level=heading_level,
                        ),
                        segment_type=segment_type,
                    )
                )
                paragraph_count += 1
                block_index += 1

            elif isinstance(child, CT_Tbl):
                table = Table(child, doc)
                raw_rows = [
                    [cell.text.strip() for cell in row.cells]
                    for row in table.rows
                ]
                non_empty_rows = [row for row in raw_rows if any(cell for cell in row)]
                if not non_empty_rows:
                    continue

                headers = non_empty_rows[0]
                data_rows = non_empty_rows[1:]
                tables.append(
                    ExtractedTable(
                        headers=headers,
                        rows=data_rows,
                        location=SourceLocation(
                            block_index=block_index,
                            section=current_section,
                            row_start=1,
                            row_end=len(non_empty_rows),
                            column_names=headers,
                        ),
                    )
                )
                block_index += 1

        core_props = doc.core_properties
        metadata: dict[str, object] = {
            "title": core_props.title or None,
            "author": core_props.author or None,
            "subject": core_props.subject or None,
            "paragraph_count": paragraph_count,
            "heading_count": heading_count,
            "table_count": len(tables),
        }

        if not segments and not tables:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.DOCX,
                status=ExtractionStatus.FAILED,
                metadata=metadata,
                warnings=["DOCX document contains no extractable text or tables."],
            )

        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.DOCX,
            status=ExtractionStatus.SUCCESS,
            content=ExtractedContent(segments=segments, tables=tables),
            metadata=metadata,
        )
