"""Strategy 5: CSV row-group-aware chunking."""

from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._table_utils import chunk_single_table
from app.chunking.strategies._utils import resolve_token_counter


class CsvRowGroupChunkingStrategy(BaseChunkingStrategy):
    """Chunks structured CSV records into complete row groups with repeated headers."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.CSV_ROW_GROUP

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Generate row-group chunks from structured CSV ExtractedTable records."""
        if not chunking_input.tables:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config
        chunks: list[GeneratedChunk] = []

        for table in chunking_input.tables:
            csv_name = table.caption or "CSV"
            csv_chunks = chunk_single_table(
                table,
                strategy_type=self.strategy_type,
                row_group_size=cfg.csv_row_group_size,
                max_tokens=cfg.max_tokens,
                token_counter=counter,
                start_chunk_index=len(chunks),
                header_prefix=f"CSV: {csv_name}",
                extra_context={"csv_source": csv_name},
            )
            chunks.extend(csv_chunks)

        return chunks
