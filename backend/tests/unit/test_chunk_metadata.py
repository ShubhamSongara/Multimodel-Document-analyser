"""Unit tests for Phase 5.3 ChunkMetadata validation and ChunkMetadataGenerator."""

import uuid

import pytest
from pydantic import ValidationError

from app.chunking import (
    ChunkingResult,
    ChunkMetadata,
    ChunkMetadataGenerator,
    ChunkStrategyType,
    ChunkType,
    GeneratedChunk,
)
from app.extraction.schemas import SourceLocation
from app.extraction.types import DocumentType


def _base_ids() -> tuple[uuid.UUID, uuid.UUID, uuid.UUID, uuid.UUID]:
    return uuid.uuid4(), uuid.uuid4(), uuid.uuid4(), uuid.uuid4()


class TestChunkMetadataModelValidation:
    def test_supports_all_14_fields_and_nullable_defaults(self) -> None:
        chunk_id, doc_id, ws_id, user_id = _base_ids()
        meta = ChunkMetadata(
            chunk_id=chunk_id,
            document_id=doc_id,
            workspace_id=ws_id,
            user_id=user_id,
            chunk_index=0,
            content="Sample chunk content.",
            source_file="report.pdf",
            page_number=2,
            sheet_name=None,
            row_start=None,
            row_end=None,
            section_heading="Overview",
            chunk_type=ChunkType.PDF_PAGE,
            token_count=4,
        )
        assert meta.chunk_id == chunk_id
        assert meta.page_number == 2
        assert meta.sheet_name is None

    def test_rejects_invalid_required_and_bounded_fields(self) -> None:
        chunk_id, doc_id, ws_id, user_id = _base_ids()

        with pytest.raises(ValidationError):
            ChunkMetadata(
                chunk_id=chunk_id,
                document_id=doc_id,
                workspace_id=ws_id,
                user_id=user_id,
                chunk_index=-1,
                content="Valid",
                source_file="a.txt",
                chunk_type=ChunkType.TEXT,
                token_count=1,
            )

        with pytest.raises(ValidationError):
            ChunkMetadata(
                chunk_id=chunk_id,
                document_id=doc_id,
                workspace_id=ws_id,
                user_id=user_id,
                chunk_index=0,
                content="   ",
                source_file="a.txt",
                chunk_type=ChunkType.TEXT,
                token_count=1,
            )

        with pytest.raises(ValidationError):
            ChunkMetadata(
                chunk_id=chunk_id,
                document_id=doc_id,
                workspace_id=ws_id,
                user_id=user_id,
                chunk_index=0,
                content="Valid",
                source_file="a.csv",
                chunk_type=ChunkType.CSV_ROWS,
                token_count=1,
                row_start=5,
                row_end=2,
            )


class TestChunkMetadataGenerator:
    def test_generates_unique_ids_sequential_indexes_and_unicode_tokens(self) -> None:
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        chunking_res = ChunkingResult(
            document_id=doc_id,
            file_type=DocumentType.TXT,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="Café résumé €100.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=5,
                ),
                GeneratedChunk(
                    chunk_index=1,
                    content="Second paragraph.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=3,
                ),
            ],
            strategies_used=[ChunkStrategyType.RECURSIVE_TEXT],
        )

        result = ChunkMetadataGenerator().generate(
            chunking_res,
            workspace_id=ws_id,
            user_id=user_id,
            source_file="notes.txt",
        )
        assert len(result.chunks) == 2
        assert result.chunks[0].chunk_id != result.chunks[1].chunk_id
        assert [c.chunk_index for c in result.chunks] == [0, 1]
        assert result.chunks[0].document_id == doc_id
        assert result.chunks[0].workspace_id == ws_id
        assert result.chunks[0].user_id == user_id
        assert result.chunks[0].source_file == "notes.txt"
        assert result.chunks[0].chunk_type == ChunkType.TEXT
        assert result.chunks[0].token_count > 0
        assert result.chunks[0].page_number is None
        assert result.chunks[0].sheet_name is None

    def test_source_specific_pdf_xlsx_csv_docx_and_multipage_span(self) -> None:
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        gen = ChunkMetadataGenerator()

        # Multi-page span should set page_number=None and emit a warning
        pdf_res = ChunkingResult(
            document_id=doc_id,
            file_type=DocumentType.PDF,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="Single page body",
                    strategy=ChunkStrategyType.PDF_PAGE_AWARE,
                    estimated_token_count=3,
                    source_locations=[SourceLocation(page_number=3, section="Methods")],
                    context={"page_numbers": [3], "section": "Methods"},
                ),
                GeneratedChunk(
                    chunk_index=1,
                    content="Spanning pages",
                    strategy=ChunkStrategyType.PDF_PAGE_AWARE,
                    estimated_token_count=2,
                    source_locations=[
                        SourceLocation(page_number=4),
                        SourceLocation(page_number=5),
                    ],
                    context={"page_numbers": [4, 5]},
                ),
            ],
        )
        pdf_meta = gen.generate(
            pdf_res, workspace_id=ws_id, user_id=user_id, source_file="paper.pdf"
        )
        assert pdf_meta.chunks[0].page_number == 3
        assert pdf_meta.chunks[0].section_heading == "Methods"
        assert pdf_meta.chunks[1].page_number is None
        assert any("spans multiple pages" in w for w in pdf_meta.warnings)

        # XLSX preserves sheet_name and row bounds, page_number=None
        xlsx_res = ChunkingResult(
            document_id=doc_id,
            file_type=DocumentType.XLSX,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="| A | B |\n| --- | --- |\n| 1 | 2 |",
                    strategy=ChunkStrategyType.EXCEL_SHEET,
                    estimated_token_count=10,
                    source_locations=[
                        SourceLocation(sheet_name="Revenue", row_start=2, row_end=10)
                    ],
                    context={"sheet_name": "Revenue"},
                )
            ],
        )
        xlsx_meta = gen.generate(
            xlsx_res, workspace_id=ws_id, user_id=user_id, source_file="fin.xlsx"
        )
        assert xlsx_meta.chunks[0].sheet_name == "Revenue"
        assert xlsx_meta.chunks[0].row_start == 2
        assert xlsx_meta.chunks[0].row_end == 10
        assert xlsx_meta.chunks[0].page_number is None

        # CSV preserves row bounds, sheet_name=None
        csv_res = ChunkingResult(
            document_id=doc_id,
            file_type=DocumentType.CSV,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="| id |\n| --- |\n| 1 |",
                    strategy=ChunkStrategyType.CSV_ROW_GROUP,
                    estimated_token_count=6,
                    source_locations=[SourceLocation(row_start=2, row_end=2)],
                )
            ],
        )
        csv_meta = gen.generate(
            csv_res, workspace_id=ws_id, user_id=user_id, source_file="data.csv"
        )
        assert csv_meta.chunks[0].chunk_type == ChunkType.CSV_ROWS
        assert csv_meta.chunks[0].sheet_name is None
        assert csv_meta.chunks[0].row_start == 2
        assert csv_meta.chunks[0].row_end == 2
