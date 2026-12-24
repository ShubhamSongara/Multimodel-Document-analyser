"""Unit tests for all seven Phase 5.2 chunking strategies, registry, and config."""

import uuid

import pytest
from pydantic import ValidationError

from app.chunking import (
    ChunkingConfig,
    ChunkingInput,
    ChunkingStrategyRegistry,
    ChunkStrategyType,
    DocumentChunker,
    EstimatedTokenCounter,
    create_default_chunking_registry,
)
from app.chunking.strategies import (
    CsvRowGroupChunkingStrategy,
    ExcelSheetChunkingStrategy,
    HeadingAwareChunkingStrategy,
    ImageMultimodalChunkingStrategy,
    PdfPageAwareChunkingStrategy,
    RecursiveTextChunkingStrategy,
    TableAwareChunkingStrategy,
)
from app.cleaning.schemas import CleanedDocument
from app.core.exceptions import (
    ChunkingStrategyNotFoundError,
    ChunkingStrategyRegistrationError,
)
from app.extraction.schemas import (
    ExtractedContent,
    ExtractedTable,
    ExtractionStatus,
    SourceLocation,
    TextSegment,
)
from app.extraction.types import DocumentType


def _cleaned_doc(
    file_type: DocumentType,
    *,
    segments: list[TextSegment] | None = None,
    tables: list[ExtractedTable] | None = None,
    metadata: dict[str, object] | None = None,
) -> CleanedDocument:
    return CleanedDocument(
        document_id=uuid.uuid4(),
        file_type=file_type,
        extraction_status=ExtractionStatus.SUCCESS,
        content=ExtractedContent(segments=segments or [], tables=tables or []),
        metadata=metadata or {},
        warnings=[],
    )


class TestConfigAndTokenizer:
    def test_config_validation_rejects_invalid_bounds(self) -> None:
        with pytest.raises(ValidationError):
            ChunkingConfig(target_tokens=100, max_tokens=50)
        with pytest.raises(ValidationError):
            ChunkingConfig(target_tokens=100, overlap_tokens=100)
        with pytest.raises(ValidationError):
            ChunkingConfig(target_tokens=50, min_tokens=80)

    def test_estimated_token_counter(self) -> None:
        counter = EstimatedTokenCounter()
        assert counter.is_exact is False
        assert counter.count_tokens("") == 0
        assert counter.count_tokens("   ") == 0
        assert counter.count_tokens("Hello world!") >= 2


class TestNormalTextStrategy:
    def test_recursive_text_splits_large_paragraphs_with_overlap_and_unicode(self) -> None:
        cfg = ChunkingConfig(target_tokens=30, max_tokens=45, min_tokens=10, overlap_tokens=8)
        sentences = [f"Café sentence number {i} has several words for testing." for i in range(12)]
        doc = _cleaned_doc(
            DocumentType.TXT,
            segments=[
                TextSegment(
                    text=" ".join(sentences),
                    location=SourceLocation(line_start=1, line_end=1),
                )
            ],
        )
        chunks = RecursiveTextChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, segments=doc.content.segments, config=cfg)
        )
        assert len(chunks) > 1
        assert all(c.content.strip() for c in chunks)
        assert all(c.estimated_token_count <= cfg.max_tokens for c in chunks)
        assert all(c.source_locations for c in chunks)

    def test_empty_and_whitespace_only_produce_no_chunks(self) -> None:
        doc = _cleaned_doc(DocumentType.TXT, segments=[TextSegment(text="   \n\t  ")])
        chunks = RecursiveTextChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, segments=doc.content.segments)
        )
        assert chunks == []


class TestHeadingAwareStrategy:
    def test_preserves_heading_hierarchy_and_retains_context_across_splits(self) -> None:
        cfg = ChunkingConfig(target_tokens=30, max_tokens=45, min_tokens=10, overlap_tokens=5)
        long_body = " ".join(f"Detail sentence {i} explains architecture." for i in range(15))
        segments = [
            TextSegment(
                text="Architecture",
                location=SourceLocation(heading_level=1, section="Architecture"),
                segment_type="heading",
            ),
            TextSegment(
                text="Storage",
                location=SourceLocation(heading_level=2, section="Storage"),
                segment_type="heading",
            ),
            TextSegment(text=long_body, segment_type="paragraph"),
            TextSegment(
                text="Empty Section",
                location=SourceLocation(heading_level=2, section="Empty Section"),
                segment_type="heading",
            ),
        ]
        doc = _cleaned_doc(DocumentType.DOCX, segments=segments)
        chunks = HeadingAwareChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, segments=segments, config=cfg)
        )
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.content.startswith("Architecture > Storage")
            assert chunk.context["heading_hierarchy"] == ["Architecture", "Storage"]


class TestTabularStrategies:
    def test_table_aware_repeats_headers_preserves_empty_cells_and_row_ranges(self) -> None:
        cfg = ChunkingConfig(table_row_group_size=2, target_tokens=200, max_tokens=300)
        table = ExtractedTable(
            headers=["Name", "Score", "Notes"],
            rows=[
                ["Alice", "95", ""],
                ["Bob", "88", "Good"],
                ["Cara", "91", "Top"],
            ],
            location=SourceLocation(row_start=1, row_end=4, col_start=1, col_end=3),
            caption="Results",
        )
        doc = _cleaned_doc(DocumentType.DOCX, tables=[table])
        chunks = TableAwareChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, tables=[table], config=cfg)
        )
        assert len(chunks) == 2
        assert "| Name | Score | Notes |" in chunks[0].content
        assert "| Name | Score | Notes |" in chunks[1].content
        assert chunks[0].source_locations[0].row_start == 2
        assert chunks[0].source_locations[0].row_end == 3
        assert chunks[1].source_locations[0].row_start == 4
        assert chunks[1].source_locations[0].row_end == 4

    def test_excel_never_mixes_sheets_and_preserves_sheet_names(self) -> None:
        cfg = ChunkingConfig(excel_row_group_size=2, target_tokens=200, max_tokens=300)
        t1 = ExtractedTable(
            headers=["A", "B"],
            rows=[["1", "2"], ["3", "4"], ["5", "6"]],
            location=SourceLocation(sheet_name="Sales", row_start=1, row_end=4),
        )
        t2 = ExtractedTable(
            headers=["X"],
            rows=[["9"]],
            location=SourceLocation(sheet_name="Costs", row_start=1, row_end=2),
        )
        doc = _cleaned_doc(DocumentType.XLSX, tables=[t1, t2])
        chunks = ExcelSheetChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, tables=[t1, t2], config=cfg)
        )
        assert len(chunks) == 3
        assert chunks[0].context["sheet_name"] == "Sales"
        assert chunks[1].context["sheet_name"] == "Sales"
        assert chunks[2].context["sheet_name"] == "Costs"

    def test_csv_handles_commas_multiline_and_row_groups(self) -> None:
        cfg = ChunkingConfig(csv_row_group_size=2, target_tokens=200, max_tokens=300)
        table = ExtractedTable(
            headers=["id", "desc"],
            rows=[
                ["1", "hello, world"],
                ["2", "line1\nline2"],
                ["3", ""],
            ],
            location=SourceLocation(row_start=1, row_end=4),
            caption="items.csv",
        )
        doc = _cleaned_doc(DocumentType.CSV, tables=[table])
        chunks = CsvRowGroupChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, tables=[table], config=cfg)
        )
        assert len(chunks) == 2
        assert "hello, world" in chunks[0].content
        assert "line1 line2" in chunks[0].content
        assert "| id | desc |" in chunks[1].content


class TestImageAndPdfStrategies:
    def test_image_combines_and_preserves_ocr_and_vision_for_long_ocr(self) -> None:
        cfg = ChunkingConfig(target_tokens=40, max_tokens=60, min_tokens=10, overlap_tokens=5)
        long_ocr = " ".join(f"Token{i}" for i in range(60))
        segments = [
            TextSegment(
                text=long_ocr,
                location=SourceLocation(bbox=[1.0, 2.0, 30.0, 20.0], confidence=0.91),
                segment_type="ocr_text",
            ),
            TextSegment(
                text="A bar chart comparing Q1 and Q2.",
                segment_type="visual_description",
            ),
        ]
        doc = _cleaned_doc(
            DocumentType.IMAGE,
            segments=segments,
            metadata={"image_format": "PNG", "width": 400, "height": 200},
        )
        chunks = ImageMultimodalChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, segments=segments, config=cfg)
        )
        assert len(chunks) > 1
        assert all("A bar chart comparing Q1 and Q2." in c.content for c in chunks)
        assert all(c.context["has_ocr"] and c.context["has_visual_description"] for c in chunks)

    def test_pdf_respects_page_boundaries_and_section_context(self) -> None:
        segments = [
            TextSegment(
                text="Financials",
                location=SourceLocation(page_number=1, heading_level=1),
                segment_type="heading",
            ),
            TextSegment(
                text="Page 1 body.",
                location=SourceLocation(page_number=1),
                segment_type="page_text",
            ),
            TextSegment(
                text="Page 2 body.",
                location=SourceLocation(page_number=2),
                segment_type="page_text",
            ),
        ]
        doc = _cleaned_doc(DocumentType.PDF, segments=segments)
        chunks = PdfPageAwareChunkingStrategy().chunk(
            ChunkingInput(cleaned_document=doc, segments=segments)
        )
        assert len(chunks) == 2
        assert chunks[0].context["page_numbers"] == [1]
        assert chunks[0].context["section"] == "Financials"
        assert chunks[1].context["page_numbers"] == [2]
        assert chunks[1].context["section"] == "Financials"


class TestRegistryAndRouter:
    def test_registry_prevents_conflicts_and_detects_missing(self) -> None:
        reg = create_default_chunking_registry()
        assert reg.registered_strategies() == frozenset(ChunkStrategyType)

        with pytest.raises(ChunkingStrategyRegistrationError):
            reg.register(RecursiveTextChunkingStrategy())

        empty_reg = ChunkingStrategyRegistry()
        with pytest.raises(ChunkingStrategyNotFoundError):
            empty_reg.get_strategy(ChunkStrategyType.PDF_PAGE_AWARE)

    def test_chunker_is_deterministic_and_non_destructive(self) -> None:
        doc = _cleaned_doc(
            DocumentType.TXT,
            segments=[TextSegment(text="First paragraph.\n\nSecond paragraph.")],
        )
        snapshot = doc.model_copy(deep=True)
        chunker = DocumentChunker()
        r1 = chunker.chunk(doc)
        r2 = chunker.chunk(doc)
        assert doc == snapshot
        assert r1.chunks == r2.chunks
        assert [c.chunk_index for c in r1.chunks] == list(range(len(r1.chunks)))
