"""Stage 5.4 ChunkingEvaluationRunner orchestrating reproducible evaluation."""

import uuid

from sqlalchemy.orm import Session

from app.chunking.config import ChunkingConfig
from app.chunking.evaluation.dataset import EvaluationDocumentSpec
from app.chunking.evaluation.metrics import (
    aggregate_metadata_results,
    aggregate_sentence_results,
    build_default_recommendations,
    compare_chunk_sizes,
    evaluate_document_size,
    evaluate_overlap,
    evaluate_retrieval_usefulness,
    evaluate_sentence_integrity,
    evaluate_table_readability,
    validate_chunk_metadata,
)
from app.chunking.evaluation.schemas import (
    ChunkingEvaluationReport,
    ChunkSizeComparisonRow,
    DocumentSizeMetrics,
    EvaluationConfig,
    MetadataValidationResult,
    OverlapMetrics,
    RetrievalEvalCase,
    RetrievalUsefulnessSummary,
    SentenceIntegrityResult,
    TableReadabilityResult,
)
from app.chunking.metadata_schemas import ChunkMetadata
from app.chunking.metadata_service import ChunkMetadataGenerator
from app.chunking.processor import DocumentChunker
from app.chunking.schemas import ChunkingResult
from app.cleaning import DocumentCleaner
from app.cleaning.schemas import CleanedDocument
from app.core.config import Settings
from app.core.document_status import DocumentStatus
from app.extraction.registry import ExtractorRegistry
from app.models import Document
from app.services.document_processor_service import DocumentProcessor
from app.services.storage_service import StorageService


class ChunkingEvaluationRunner:
    """Runs reproducible Stage 5.4 evaluations on top of Phases 4 and 5.1-5.3."""

    def __init__(
        self,
        *,
        db: Session,
        settings: Settings,
        extractor_registry: ExtractorRegistry,
        eval_config: EvaluationConfig | None = None,
    ) -> None:
        self._db = db
        self._settings = settings
        self._processor = DocumentProcessor(
            db, registry=extractor_registry, settings=settings
        )
        self._cleaner = DocumentCleaner()
        self._eval_config = eval_config or EvaluationConfig()

    def _ingest_and_clean(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        specs: list[EvaluationDocumentSpec],
    ) -> list[tuple[EvaluationDocumentSpec, Document, CleanedDocument]]:
        """Persist synthetic docs in storage/DB once, then extract and clean once."""
        storage = StorageService(self._settings)
        storage.documents_dir.mkdir(parents=True, exist_ok=True)
        prepared: list[tuple[EvaluationDocumentSpec, Document, CleanedDocument]] = []

        for spec in specs:
            stored_name = f"{uuid.uuid4().hex}.{spec.extension}"
            target = storage.documents_dir / stored_name
            target.write_bytes(spec.file_path.read_bytes())

            doc = Document(
                workspace_id=workspace_id,
                user_id=user_id,
                original_filename=spec.filename,
                stored_filename=stored_name,
                file_extension=spec.extension,
                mime_type=spec.mime_type,
                file_size_bytes=target.stat().st_size,
                storage_path=f"documents/{stored_name}",
                checksum="eval-checksum",
                status=DocumentStatus.PENDING_PROCESSING.value,
            )
            self._db.add(doc)
            self._db.flush()

            extracted = self._processor.process_document(document_id=doc.id, user_id=user_id)
            cleaned = self._cleaner.clean(extracted)
            prepared.append((spec, doc, cleaned))

        self._db.commit()
        return prepared

    def evaluate(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        specs: list[EvaluationDocumentSpec],
        eval_cases: list[RetrievalEvalCase],
    ) -> ChunkingEvaluationReport:
        """Execute all Stage 5.4 evaluation checks and build a structured report."""
        prepared = self._ingest_and_clean(
            user_id=user_id, workspace_id=workspace_id, specs=specs
        )

        default_cfg = ChunkingConfig.from_settings(self._settings)
        default_chunker = DocumentChunker(config=default_cfg)
        default_meta_gen = ChunkMetadataGenerator(config=default_cfg)

        size_results: list[DocumentSizeMetrics] = []
        sentence_results: list[SentenceIntegrityResult] = []
        metadata_results: list[MetadataValidationResult] = []
        default_all_metadata: list[ChunkMetadata] = []
        formats_seen = list(dict.fromkeys(cleaned.file_type for _, _, cleaned in prepared))

        for spec, doc, cleaned in prepared:
            chunked = default_chunker.chunk(cleaned)
            meta_res = default_meta_gen.generate_for_document(chunked, document=doc)
            default_all_metadata.extend(meta_res.chunks)

            size_results.append(
                evaluate_document_size(
                    document_label=spec.label,
                    size_category=spec.size_category,
                    cleaned_document=cleaned,
                    chunking_result=chunked,
                    config=default_cfg,
                )
            )
            sentence_results.append(evaluate_sentence_integrity(chunked))
            metadata_results.append(
                validate_chunk_metadata(
                    meta_res.chunks,
                    expected_document_id=str(doc.id),
                    expected_workspace_id=str(workspace_id),
                    expected_user_id=str(user_id),
                    expected_source_file=doc.original_filename,
                    file_type=cleaned.file_type,
                )
            )

        agg_sentence = aggregate_sentence_results(sentence_results)
        agg_metadata = aggregate_metadata_results(metadata_results)
        table_readability: TableReadabilityResult = evaluate_table_readability(
            default_all_metadata
        )

        # Overlap comparison on large prose documents
        overlap_results: list[OverlapMetrics] = []
        large_prose = [
            cleaned
            for spec, _, cleaned in prepared
            if spec.size_category == "large" and spec.extension in {"txt", "md"}
        ]
        for idx, ov_cfg in enumerate(self._eval_config.overlap_configs):
            ov_chunker = DocumentChunker(config=ov_cfg)
            for doc_idx, cleaned in enumerate(large_prose):
                ov_res = ov_chunker.chunk(cleaned)
                overlap_results.append(
                    evaluate_overlap(
                        config_label=f"ov_{idx}_doc_{doc_idx}",
                        chunking_result=ov_res,
                        config=ov_cfg,
                        excessive_overlap_ratio=self._eval_config.excessive_overlap_ratio,
                    )
                )

        # Chunk-size & retrieval usefulness comparison across size_configs
        size_comparisons: list[ChunkSizeComparisonRow] = []
        retrieval_comparisons: list[RetrievalUsefulnessSummary] = []

        for cfg in self._eval_config.size_configs:
            label = f"target={cfg.target_tokens},max={cfg.max_tokens},ov={cfg.overlap_tokens}"
            chunker = DocumentChunker(config=cfg)
            meta_gen = ChunkMetadataGenerator(config=cfg)

            cfg_chunking_results: list[ChunkingResult] = []
            cfg_all_metadata: list[ChunkMetadata] = []
            for _, doc, cleaned in prepared:
                c_res = chunker.chunk(cleaned)
                m_res = meta_gen.generate_for_document(c_res, document=doc)
                cfg_chunking_results.append(c_res)
                cfg_all_metadata.extend(m_res.chunks)

            size_comparisons.append(
                compare_chunk_sizes(
                    config_label=label,
                    config=cfg,
                    chunking_results=cfg_chunking_results,
                )
            )
            retrieval_comparisons.append(
                evaluate_retrieval_usefulness(
                    config_label=label,
                    chunks=cfg_all_metadata,
                    eval_cases=eval_cases,
                    top_k=self._eval_config.top_k,
                )
            )

        passed_checks: list[str] = []
        failed_checks: list[str] = []
        warnings: list[str] = []

        if all(r.empty_chunk_count == 0 and r.content_preserved for r in size_results):
            passed_checks.append(
                "All small and large documents preserved content with 0 empty chunks."
            )
        else:
            failed_checks.append("One or more documents had empty chunks or content loss.")

        if agg_sentence.corrupted_boundary_count == 0:
            passed_checks.append("Zero corrupted mid-word boundaries detected.")
        else:
            failed_checks.append(
                f"Detected {agg_sentence.corrupted_boundary_count} corrupted boundary(ies)."
            )
        if agg_sentence.suspicious_boundary_count > 0:
            warnings.append(
                f"{agg_sentence.suspicious_boundary_count} suspicious mid-sentence boundary(ies) "
                "flagged for review."
            )

        if (
            table_readability.headers_preserved
            and table_readability.row_column_aligned
            and table_readability.row_ranges_valid
        ):
            passed_checks.append("All tabular chunks preserved headers, alignment, and row ranges.")
        else:
            failed_checks.append("Table readability checks reported structural issues.")

        if (
            agg_metadata.all_required_present
            and agg_metadata.sequential_indexes_valid
            and agg_metadata.token_counts_consistent
            and agg_metadata.source_refs_valid
        ):
            passed_checks.append("All 14 Stage 5.3 metadata fields validated across corpus.")
        else:
            failed_checks.append("Stage 5.3 metadata validation reported inconsistencies.")

        recommendations = build_default_recommendations(
            size_comparisons, retrieval_comparisons
        )

        return ChunkingEvaluationReport(
            formats_evaluated=formats_seen,
            document_size_results=size_results,
            overlap_results=overlap_results,
            sentence_integrity=agg_sentence,
            table_readability=table_readability,
            metadata_validation=agg_metadata,
            size_comparisons=size_comparisons,
            retrieval_comparisons=retrieval_comparisons,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            warnings=warnings,
            recommendations=recommendations,
        )
