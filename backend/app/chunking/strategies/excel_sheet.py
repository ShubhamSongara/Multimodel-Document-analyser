"""Strategy 4: Excel sheet and row-group-aware chunking."""

from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._table_utils import chunk_single_table
from app.chunking.strategies._utils import resolve_token_counter


class ExcelSheetChunkingStrategy(BaseChunkingStrategy):
    """Chunks each XLSX worksheet independently by row groups with sheet context."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.EXCEL_SHEET

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Generate row-group chunks per worksheet without mixing sheets."""
        if not chunking_input.tables:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config
        chunks: list[GeneratedChunk] = []

        for table in chunking_input.tables:
            sheet_name = (
                table.location.sheet_name
                if table.location and table.location.sheet_name
                else table.caption or "Sheet"
            )
            prefix = f"Worksheet: {sheet_name}"
            sheet_chunks = chunk_single_table(
                table,
                strategy_type=self.strategy_type,
                row_group_size=cfg.excel_row_group_size,
                max_tokens=cfg.max_tokens,
                token_counter=counter,
                start_chunk_index=len(chunks),
                header_prefix=prefix,
                extra_context={"sheet_name": sheet_name},
            )
            chunks.extend(sheet_chunks)

        return chunks
