"""Central Phase 5.2 document chunking processor and mixed-content router."""

from app.chunking.base import ChunkingInput
from app.chunking.config import ChunkingConfig
from app.chunking.factory import create_default_chunking_registry
from app.chunking.registry import ChunkingStrategyRegistry
from app.chunking.schemas import ChunkingResult, ChunkStrategyType, GeneratedChunk
from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.cleaning.schemas import CleanedDocument
from app.core.exceptions import ChunkingError
from app.core.logging import get_logger
from app.extraction.schemas import ExtractedTable, TextSegment
from app.extraction.types import DocumentType

logger = get_logger(__name__)


class DocumentChunker:
    """Routes Phase 5.1 CleanedDocument content to registered Phase 5.2 strategies."""

    def __init__(
        self,
        *,
        registry: ChunkingStrategyRegistry | None = None,
        config: ChunkingConfig | None = None,
        token_counter: TokenCounter | None = None,
    ) -> None:
        self._registry = (
            registry if registry is not None else create_default_chunking_registry()
        )
        self._config = config if config is not None else ChunkingConfig.from_settings()
        self._token_counter = (
            token_counter
            if token_counter is not None
            else EstimatedTokenCounter(chars_per_token=self._config.chars_per_token)
        )

    def _select_segment_strategy(
        self,
        file_type: DocumentType,
        segments: list[TextSegment],
    ) -> ChunkStrategyType:
        """Select the primary text-segment strategy using structured document metadata."""
        if file_type == DocumentType.PDF:
            return ChunkStrategyType.PDF_PAGE_AWARE
        if file_type == DocumentType.IMAGE:
            return ChunkStrategyType.IMAGE_MULTIMODAL
        if file_type in {DocumentType.DOCX, DocumentType.MARKDOWN}:
            has_headings = any(
                seg.segment_type == "heading"
                or (seg.location is not None and seg.location.heading_level is not None)
                for seg in segments
            )
            if has_headings:
                return ChunkStrategyType.HEADING_AWARE
        return ChunkStrategyType.RECURSIVE_TEXT

    def _select_table_strategy(self, file_type: DocumentType) -> ChunkStrategyType:
        """Select the tabular strategy appropriate for the document format."""
        if file_type == DocumentType.XLSX:
            return ChunkStrategyType.EXCEL_SHEET
        if file_type == DocumentType.CSV:
            return ChunkStrategyType.CSV_ROW_GROUP
        return ChunkStrategyType.TABLE_AWARE

    def _invoke_strategy(
        self,
        strategy_type: ChunkStrategyType,
        *,
        cleaned_document: CleanedDocument,
        segments: list[TextSegment],
        tables: list[ExtractedTable],
        warnings: list[str],
    ) -> list[GeneratedChunk]:
        strategy = self._registry.get_strategy(strategy_type)
        chunking_input = ChunkingInput(
            cleaned_document=cleaned_document,
            segments=segments,
            tables=tables,
            config=self._config,
            token_counter=self._token_counter,
        )
        try:
            return strategy.chunk(chunking_input)
        except ChunkingError:
            raise
        except Exception as exc:
            logger.exception(
                "Chunking strategy %s failed for document_id=%s",
                strategy_type.value,
                cleaned_document.document_id,
            )
            warnings.append(
                f"Chunking strategy '{strategy_type.value}' failed ({exc.__class__.__name__})."
            )
            return []

    def chunk(self, cleaned_document: CleanedDocument) -> ChunkingResult:
        """Generate ordered, non-destructive chunks from a Phase 5.1 CleanedDocument."""
        warnings = list(cleaned_document.warnings)
        segments = cleaned_document.content.segments
        tables = cleaned_document.content.tables

        if not segments and not tables:
            return ChunkingResult(
                document_id=cleaned_document.document_id,
                file_type=cleaned_document.file_type,
                chunks=[],
                warnings=warnings,
                strategies_used=[],
            )

        collected: list[GeneratedChunk] = []
        strategies_used: list[ChunkStrategyType] = []

        # For XLSX and CSV, structured tables are authoritative; skip redundant summary segments
        if cleaned_document.file_type in {DocumentType.XLSX, DocumentType.CSV} and tables:
            non_summary_segments = [
                seg
                for seg in segments
                if seg.segment_type not in {"sheet_summary", "table_summary"}
            ]
        else:
            non_summary_segments = segments

        if non_summary_segments:
            seg_strategy = self._select_segment_strategy(
                cleaned_document.file_type, non_summary_segments
            )
            seg_chunks = self._invoke_strategy(
                seg_strategy,
                cleaned_document=cleaned_document,
                segments=non_summary_segments,
                tables=[],
                warnings=warnings,
            )
            if seg_chunks:
                strategies_used.append(seg_strategy)
                collected.extend(seg_chunks)

        if tables:
            table_strategy = self._select_table_strategy(cleaned_document.file_type)
            table_chunks = self._invoke_strategy(
                table_strategy,
                cleaned_document=cleaned_document,
                segments=[],
                tables=tables,
                warnings=warnings,
            )
            if table_chunks:
                strategies_used.append(table_strategy)
                collected.extend(table_chunks)

        # Re-index sequentially across mixed-content outputs
        ordered_chunks = [
            chunk.model_copy(update={"chunk_index": idx})
            for idx, chunk in enumerate(collected)
        ]

        return ChunkingResult(
            document_id=cleaned_document.document_id,
            file_type=cleaned_document.file_type,
            chunks=ordered_chunks,
            warnings=warnings,
            strategies_used=strategies_used,
        )
