"""Stage 5.3 chunk metadata generator consuming Stage 5.2 ChunkingResult."""

import uuid

from app.chunking.config import ChunkingConfig
from app.chunking.metadata_schemas import ChunkMetadata, ChunkMetadataResult, ChunkType
from app.chunking.schemas import ChunkingResult, ChunkStrategyType, GeneratedChunk
from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.core.exceptions import ChunkingError
from app.models.document import Document

_CHUNK_ID_NAMESPACE = uuid.UUID("7f3c8e2a-4b1d-4e9c-9a2f-1d8e6c3b5a70")


def generate_stable_chunk_id(document_id: uuid.UUID, chunk_index: int) -> uuid.UUID:
    """Return a deterministic, collision-safe UUIDv5 for (document_id, chunk_index)."""
    return uuid.uuid5(_CHUNK_ID_NAMESPACE, f"{document_id}:{chunk_index}")

_STRATEGY_TO_CHUNK_TYPE: dict[ChunkStrategyType, ChunkType] = {
    ChunkStrategyType.RECURSIVE_TEXT: ChunkType.TEXT,
    ChunkStrategyType.HEADING_AWARE: ChunkType.HEADING_SECTION,
    ChunkStrategyType.TABLE_AWARE: ChunkType.TABLE,
    ChunkStrategyType.EXCEL_SHEET: ChunkType.EXCEL_SHEET,
    ChunkStrategyType.CSV_ROW_GROUP: ChunkType.CSV_ROWS,
    ChunkStrategyType.IMAGE_MULTIMODAL: ChunkType.IMAGE_MULTIMODAL,
    ChunkStrategyType.PDF_PAGE_AWARE: ChunkType.PDF_PAGE,
}


def _resolve_page_number(
    chunk: GeneratedChunk,
    *,
    chunk_index: int,
    warnings: list[str],
) -> int | None:
    """Return a single reliable page_number, or None if absent or multi-page."""
    pages: set[int] = set()
    for loc in chunk.source_locations:
        if loc.page_number is not None:
            pages.add(loc.page_number)
    ctx_pages = chunk.context.get("page_numbers")
    if isinstance(ctx_pages, list):
        for p in ctx_pages:
            if isinstance(p, int) and p >= 1:
                pages.add(p)

    if len(pages) == 1:
        return next(iter(pages))
    if len(pages) > 1:
        sorted_pages = ", ".join(str(p) for p in sorted(pages))
        warnings.append(
            f"Chunk {chunk_index} spans multiple pages ({sorted_pages}); "
            "page_number set to None to avoid fabricating a single page."
        )
    return None


def _resolve_sheet_name(chunk: GeneratedChunk, chunk_type: ChunkType) -> str | None:
    """Return worksheet name only for Excel sheet chunks."""
    if chunk_type != ChunkType.EXCEL_SHEET:
        return None
    raw = chunk.context.get("sheet_name")
    if not raw:
        for loc in chunk.source_locations:
            if loc.sheet_name:
                raw = loc.sheet_name
                break
    if not raw or not str(raw).strip():
        return None
    return str(raw).strip()[:255]


def _resolve_row_range(
    chunk: GeneratedChunk, chunk_type: ChunkType
) -> tuple[int | None, int | None]:
    """Return (row_start, row_end) for row-based chunks when reliable bounds exist."""
    if chunk_type not in {ChunkType.EXCEL_SHEET, ChunkType.CSV_ROWS, ChunkType.TABLE}:
        return None, None

    starts = [loc.row_start for loc in chunk.source_locations if loc.row_start is not None]
    ends = [loc.row_end for loc in chunk.source_locations if loc.row_end is not None]
    if not starts:
        return None, None

    row_start = min(starts)
    row_end = max(ends) if ends else row_start
    if row_end < row_start:
        row_end = row_start
    return row_start, row_end


def _resolve_section_heading(chunk: GeneratedChunk) -> str | None:
    """Extract section heading or heading hierarchy from Stage 5.2 context/locations."""
    hierarchy = chunk.context.get("heading_hierarchy")
    if isinstance(hierarchy, list):
        cleaned_parts = [str(item).strip() for item in hierarchy if str(item).strip()]
        if cleaned_parts:
            return " > ".join(cleaned_parts)[:512]

    for key in ("heading", "section"):
        val = chunk.context.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()[:512]

    for loc in chunk.source_locations:
        if loc.section and loc.section.strip():
            return loc.section.strip()[:512]
    return None


class ChunkMetadataGenerator:
    """Generates validated 14-field Stage 5.3 metadata from Stage 5.2 ChunkingResult."""

    def __init__(
        self,
        *,
        token_counter: TokenCounter | None = None,
        config: ChunkingConfig | None = None,
    ) -> None:
        cfg = config or ChunkingConfig.from_settings()
        self._token_counter = (
            token_counter
            if token_counter is not None
            else EstimatedTokenCounter(chars_per_token=cfg.chars_per_token)
        )

    def generate(
        self,
        chunking_result: ChunkingResult,
        *,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        source_file: str,
    ) -> ChunkMetadataResult:
        """Build validated ChunkMetadata records for every chunk in chunking_result."""
        cleaned_source_file = source_file.strip()
        if not cleaned_source_file:
            raise ChunkingError("source_file must not be empty when generating chunk metadata.")

        warnings = list(chunking_result.warnings)
        metadata_items: list[ChunkMetadata] = []

        for expected_idx, gen_chunk in enumerate(chunking_result.chunks):
            chunk_type = _STRATEGY_TO_CHUNK_TYPE.get(gen_chunk.strategy)
            if chunk_type is None:
                raise ChunkingError(
                    f"Unsupported Stage 5.2 strategy '{gen_chunk.strategy}' for metadata mapping."
                )

            page_number = _resolve_page_number(
                gen_chunk, chunk_index=expected_idx, warnings=warnings
            )
            sheet_name = _resolve_sheet_name(gen_chunk, chunk_type)
            row_start, row_end = _resolve_row_range(gen_chunk, chunk_type)
            section_heading = _resolve_section_heading(gen_chunk)
            token_count = self._token_counter.count_tokens(gen_chunk.content)

            metadata_items.append(
                ChunkMetadata(
                    chunk_id=generate_stable_chunk_id(
                        chunking_result.document_id, expected_idx
                    ),
                    document_id=chunking_result.document_id,
                    workspace_id=workspace_id,
                    user_id=user_id,
                    chunk_index=expected_idx,
                    content=gen_chunk.content,
                    source_file=cleaned_source_file,
                    page_number=page_number,
                    sheet_name=sheet_name,
                    row_start=row_start,
                    row_end=row_end,
                    section_heading=section_heading,
                    chunk_type=chunk_type,
                    token_count=token_count,
                )
            )

        return ChunkMetadataResult(
            document_id=chunking_result.document_id,
            workspace_id=workspace_id,
            user_id=user_id,
            file_type=chunking_result.file_type,
            source_file=cleaned_source_file,
            chunks=metadata_items,
            warnings=warnings,
            token_count_is_exact=self._token_counter.is_exact,
            tokenizer_method=self._token_counter.method,
        )

    def generate_for_document(
        self,
        chunking_result: ChunkingResult,
        *,
        document: Document,
    ) -> ChunkMetadataResult:
        """Build ChunkMetadataResult using ownership and filename from a Document ORM record."""
        if chunking_result.document_id != document.id:
            raise ChunkingError(
                "ChunkingResult document_id does not match the provided Document record."
            )
        return self.generate(
            chunking_result,
            workspace_id=document.workspace_id,
            user_id=document.user_id,
            source_file=document.original_filename,
        )
