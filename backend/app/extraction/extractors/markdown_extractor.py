"""Markdown document extractor preserving headings, lists, and code blocks."""

import re
from typing import ClassVar

from app.extraction.base import BaseExtractor
from app.extraction.extractors.txt_extractor import decode_text_bytes
from app.extraction.schemas import (
    ExtractedContent,
    ExtractionResult,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType, ExtractionInput

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LIST_ITEM_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+(.+)$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)(.*)$")


class MarkdownExtractor(BaseExtractor):
    """Extracts headings, paragraphs, lists, and code blocks from Markdown files."""

    name: ClassVar[str] = "markdown_extractor"
    supported_types: ClassVar[frozenset[DocumentType]] = frozenset({DocumentType.MARKDOWN})

    def extract(self, extraction_input: ExtractionInput) -> ExtractionResult:
        """Parse Markdown structure while preserving line ranges and heading hierarchy."""
        if extraction_input.file_size_bytes == 0 or extraction_input.file_path.stat().st_size == 0:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.MARKDOWN,
                status=ExtractionStatus.FAILED,
                metadata={"line_count": 0, "heading_count": 0},
                warnings=["Markdown file is empty (0 bytes)."],
            )

        text, encoding, warnings, had_decode_errors = decode_text_bytes(extraction_input.file_path)
        lines = text.splitlines()
        segments: list[TextSegment] = []

        current_section: str | None = None
        heading_count = 0
        code_block_count = 0
        block_index = 0

        para_lines: list[str] = []
        para_start: int | None = None

        in_code_block = False
        code_fence = ""
        code_lines: list[str] = []
        code_start = 1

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
                                section=current_section,
                            ),
                            segment_type="paragraph",
                        )
                    )
                    block_index += 1
            para_lines = []
            para_start = None

        for line_no, raw_line in enumerate(lines, start=1):
            fence_match = _FENCE_RE.match(raw_line)
            if in_code_block:
                code_lines.append(raw_line)
                if fence_match and fence_match.group(1).startswith(code_fence[0]):
                    segments.append(
                        TextSegment(
                            text="\n".join(code_lines),
                            location=SourceLocation(
                                line_start=code_start,
                                line_end=line_no,
                                block_index=block_index,
                                section=current_section,
                            ),
                            segment_type="code_block",
                        )
                    )
                    block_index += 1
                    code_block_count += 1
                    in_code_block = False
                    code_lines = []
                continue

            if fence_match:
                _flush_paragraph(line_no - 1)
                in_code_block = True
                code_fence = fence_match.group(1)
                code_start = line_no
                code_lines = [raw_line]
                continue

            heading_match = _ATX_HEADING_RE.match(raw_line)
            if heading_match:
                _flush_paragraph(line_no - 1)
                level = len(heading_match.group(1))
                heading_text = heading_match.group(2).strip()
                current_section = heading_text
                heading_count += 1
                segments.append(
                    TextSegment(
                        text=heading_text,
                        location=SourceLocation(
                            line_start=line_no,
                            line_end=line_no,
                            block_index=block_index,
                            section=current_section,
                            heading_level=level,
                        ),
                        segment_type="heading",
                    )
                )
                block_index += 1
                continue

            if _LIST_ITEM_RE.match(raw_line):
                _flush_paragraph(line_no - 1)
                segments.append(
                    TextSegment(
                        text=raw_line.strip(),
                        location=SourceLocation(
                            line_start=line_no,
                            line_end=line_no,
                            block_index=block_index,
                            section=current_section,
                        ),
                        segment_type="list_item",
                    )
                )
                block_index += 1
                continue

            if raw_line.strip() == "":
                _flush_paragraph(line_no - 1)
            else:
                if para_start is None:
                    para_start = line_no
                para_lines.append(raw_line.rstrip())

        if in_code_block and code_lines:
            warnings.append("Unclosed fenced code block reached end of file.")
            segments.append(
                TextSegment(
                    text="\n".join(code_lines),
                    location=SourceLocation(
                        line_start=code_start,
                        line_end=len(lines),
                        block_index=block_index,
                        section=current_section,
                    ),
                    segment_type="code_block",
                )
            )
            code_block_count += 1
        else:
            _flush_paragraph(len(lines))

        metadata = {
            "encoding": encoding,
            "line_count": len(lines),
            "heading_count": heading_count,
            "code_block_count": code_block_count,
        }

        if not segments:
            return ExtractionResult(
                document_id=extraction_input.document_id,
                file_type=DocumentType.MARKDOWN,
                status=ExtractionStatus.FAILED,
                metadata=metadata,
                warnings=warnings + ["Markdown file contains only whitespace."],
            )

        status = ExtractionStatus.PARTIAL if had_decode_errors else ExtractionStatus.SUCCESS
        return ExtractionResult(
            document_id=extraction_input.document_id,
            file_type=DocumentType.MARKDOWN,
            status=status,
            content=ExtractedContent(segments=segments),
            metadata=metadata,
            warnings=warnings,
        )
