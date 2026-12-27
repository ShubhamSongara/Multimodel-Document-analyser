"""Strategy 4: Excel sheet and row-group-aware chunking with sheet summaries."""

from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._table_utils import chunk_single_table
from app.chunking.strategies._utils import resolve_token_counter


class ExcelSheetChunkingStrategy(BaseChunkingStrategy):
    """Chunks each XLSX worksheet independently with sheet summary and row groups."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.EXCEL_SHEET

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Generate worksheet summary + row-group chunks per sheet without mixing sheets."""
        if not chunking_input.tables:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config
        chunks: list[GeneratedChunk] = []

        summary_by_sheet = {
            seg.location.sheet_name: seg
            for seg in chunking_input.segments
            if seg.segment_type == "sheet_summary"
            and seg.text.strip()
            and seg.location is not None
            and seg.location.sheet_name
        }

        for table in chunking_input.tables:
            sheet_name = (
                table.location.sheet_name
                if table.location and table.location.sheet_name
                else table.caption or "Sheet"
            )
            summary_seg = summary_by_sheet.get(sheet_name)
            if summary_seg is not None:
                summary_text = summary_seg.text.strip()
                chunks.append(
                    GeneratedChunk(
                        chunk_index=len(chunks),
                        content=summary_text,
                        strategy=self.strategy_type,
                        estimated_token_count=counter.count_tokens(summary_text),
                        token_count_is_exact=counter.is_exact,
                        source_locations=(
                            [summary_seg.location.model_copy(deep=True)]
                            if summary_seg.location
                            else []
                        ),
                        context={"sheet_name": sheet_name, "is_sheet_summary": True},
                    )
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
