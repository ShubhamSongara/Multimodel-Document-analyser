"""Strategy 3: Table-aware chunking preserving headers, rows, and table boundaries."""

from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._table_utils import chunk_single_table
from app.chunking.strategies._utils import resolve_token_counter


class TableAwareChunkingStrategy(BaseChunkingStrategy):
    """Chunks structured tables by row groups while repeating column headers."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.TABLE_AWARE

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Generate row-group chunks for each ExtractedTable without mixing tables."""
        if not chunking_input.tables:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config
        chunks: list[GeneratedChunk] = []

        for table_idx, table in enumerate(chunking_input.tables):
            prefix = f"Table: {table.caption}" if table.caption else ""
            table_chunks = chunk_single_table(
                table,
                strategy_type=self.strategy_type,
                row_group_size=cfg.table_row_group_size,
                max_tokens=cfg.max_tokens,
                token_counter=counter,
                start_chunk_index=len(chunks),
                header_prefix=prefix,
                extra_context={"table_index": table_idx},
            )
            chunks.extend(table_chunks)

        return chunks
