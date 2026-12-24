"""Unit tests for Phase 5 Stage 5.4 evaluation metrics."""

import uuid

from app.chunking import (
    ChunkingConfig,
    ChunkingResult,
    ChunkMetadata,
    ChunkStrategyType,
    ChunkType,
    EstimatedTokenCounter,
    GeneratedChunk,
)
from app.chunking.evaluation import (
    RetrievalEvalCase,
    compare_chunk_sizes,
    evaluate_document_size,
    evaluate_overlap,
    evaluate_retrieval_usefulness,
    evaluate_sentence_integrity,
    evaluate_table_readability,
    validate_chunk_metadata,
)
from app.cleaning.schemas import CleanedDocument
from app.extraction.schemas import ExtractedContent, ExtractionStatus, TextSegment
from app.extraction.types import DocumentType


def _make_cleaned(text: str, file_type: DocumentType = DocumentType.TXT) -> CleanedDocument:
    return CleanedDocument(
        document_id=uuid.uuid4(),
        file_type=file_type,
        extraction_status=ExtractionStatus.SUCCESS,
        content=ExtractedContent(segments=[TextSegment(text=text)]),
    )


class TestDocumentSizeAndOverlapMetrics:
    def test_document_size_metrics_preserves_content(self) -> None:
        cleaned = _make_cleaned("Alpha beta gamma delta.")
        cfg = ChunkingConfig()
        chunked = ChunkingResult(
            document_id=cleaned.document_id,
            file_type=DocumentType.TXT,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="Alpha beta gamma delta.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=4,
                )
            ],
        )
        metrics = evaluate_document_size(
            document_label="small_txt",
            size_category="small",
            cleaned_document=cleaned,
            chunking_result=chunked,
            config=cfg,
        )
        assert metrics.chunk_count == 1
        assert metrics.empty_chunk_count == 0
        assert metrics.content_preserved is True
        assert metrics.errors == []

    def test_overlap_metrics_detects_shared_context_and_duplicates(self) -> None:
        doc_id = uuid.uuid4()
        cfg = ChunkingConfig(target_tokens=100, max_tokens=150, overlap_tokens=10)
        res = ChunkingResult(
            document_id=doc_id,
            file_type=DocumentType.TXT,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="First part ends with shared context words here.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=8,
                ),
                GeneratedChunk(
                    chunk_index=1,
                    content="shared context words here. Second part continues cleanly.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=8,
                ),
            ],
        )
        ov = evaluate_overlap(config_label="ov_10", chunking_result=res, config=cfg)
        assert ov.adjacent_pair_count == 1
        assert ov.pairs_with_shared_context == 1
        assert ov.avg_shared_tokens >= 4
        assert ov.duplicate_chunk_count == 0


class TestSentenceTableAndMetadataChecks:
    def test_sentence_integrity_flags_mid_sentence_split_and_orphan_heading(self) -> None:
        res = ChunkingResult(
            document_id=uuid.uuid4(),
            file_type=DocumentType.MARKDOWN,
            chunks=[
                GeneratedChunk(
                    chunk_index=0,
                    content="# Lonely Heading",
                    strategy=ChunkStrategyType.HEADING_AWARE,
                    estimated_token_count=3,
                ),
                GeneratedChunk(
                    chunk_index=1,
                    content="This sentence continues without ending",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=5,
                ),
                GeneratedChunk(
                    chunk_index=2,
                    content="into the next chunk.",
                    strategy=ChunkStrategyType.RECURSIVE_TEXT,
                    estimated_token_count=4,
                ),
            ],
        )
        integrity = evaluate_sentence_integrity(res)
        assert integrity.total_chunks_checked == 3
        assert integrity.suspicious_boundary_count == 2
        assert integrity.corrupted_boundary_count == 0

    def test_table_readability_validates_markdown_tables_and_flags_malformed(self) -> None:
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        valid = ChunkMetadata(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            workspace_id=ws_id,
            user_id=user_id,
            chunk_index=0,
            content="| Col1 | Col2 |\n| --- | --- |\n| A |  |",
            source_file="sheet.xlsx",
            sheet_name="Data",
            row_start=2,
            row_end=2,
            chunk_type=ChunkType.EXCEL_SHEET,
            token_count=10,
        )
        assert evaluate_table_readability([valid]).headers_preserved is True
        assert evaluate_table_readability([valid]).row_column_aligned is True

        malformed = valid.model_copy(update={"content": "Flattened text without table pipes"})
        res_bad = evaluate_table_readability([malformed])
        assert res_bad.headers_preserved is False
        assert res_bad.manual_review_required is True

    def test_metadata_validation_and_size_comparison(self) -> None:
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        counter = EstimatedTokenCounter()
        content = "Validated chunk content."
        chunk = ChunkMetadata(
            chunk_id=uuid.uuid4(),
            document_id=doc_id,
            workspace_id=ws_id,
            user_id=user_id,
            chunk_index=0,
            content=content,
            source_file="note.txt",
            chunk_type=ChunkType.TEXT,
            token_count=counter.count_tokens(content),
        )
        val = validate_chunk_metadata(
            [chunk],
            expected_document_id=str(doc_id),
            expected_workspace_id=str(ws_id),
            expected_user_id=str(user_id),
            expected_source_file="note.txt",
            file_type=DocumentType.TXT,
            token_counter=counter,
        )
        assert val.all_required_present is True
        assert val.sequential_indexes_valid is True
        assert val.token_counts_consistent is True
        assert val.source_refs_valid is True

        cfg = ChunkingConfig(target_tokens=100, max_tokens=150, overlap_tokens=10)
        comp = compare_chunk_sizes(
            config_label="test_cfg",
            config=cfg,
            chunking_results=[
                ChunkingResult(
                    document_id=doc_id,
                    file_type=DocumentType.TXT,
                    chunks=[
                        GeneratedChunk(
                            chunk_index=0,
                            content=content,
                            strategy=ChunkStrategyType.RECURSIVE_TEXT,
                            estimated_token_count=chunk.token_count,
                        )
                    ],
                )
            ],
        )
        assert comp.total_chunks == 1
        assert comp.avg_tokens == float(chunk.token_count)


class TestRetrievalUsefulness:
    def test_lexical_baseline_calculates_recall_precision_and_source_accuracy(self) -> None:
        doc_id, ws_id, user_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        counter = EstimatedTokenCounter()
        c1_text = "Quarterly revenue reached 120K in the North region."
        c2_text = "Unrelated maintenance schedule for servers."
        chunks = [
            ChunkMetadata(
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                workspace_id=ws_id,
                user_id=user_id,
                chunk_index=0,
                content=c1_text,
                source_file="report.pdf",
                page_number=2,
                chunk_type=ChunkType.PDF_PAGE,
                token_count=counter.count_tokens(c1_text),
            ),
            ChunkMetadata(
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                workspace_id=ws_id,
                user_id=user_id,
                chunk_index=1,
                content=c2_text,
                source_file="report.pdf",
                page_number=3,
                chunk_type=ChunkType.PDF_PAGE,
                token_count=counter.count_tokens(c2_text),
            ),
        ]
        cases = [
            RetrievalEvalCase(
                question_id="q1",
                question="What was the quarterly revenue in the North region?",
                category="pdf_page",
                expected_substrings=["revenue", "120K", "North"],
                expected_source_file="report.pdf",
                expected_page_number=2,
            )
        ]
        summary = evaluate_retrieval_usefulness(
            config_label="default", chunks=chunks, eval_cases=cases, top_k=1
        )
        assert summary.retrieval_hit_rate == 1.0
        assert summary.mean_recall_at_k == 1.0
        assert summary.mean_precision_at_k == 1.0
        assert summary.source_accuracy == 1.0
