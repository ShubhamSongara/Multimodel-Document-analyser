"""Strategy 1: Normal text recursive / paragraph-aware chunking."""

from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._utils import (
    deduplicate_locations,
    resolve_token_counter,
    split_text_recursively,
)


class RecursiveTextChunkingStrategy(BaseChunkingStrategy):
    """Splits normal text segments along paragraph, sentence, line, and word boundaries."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.RECURSIVE_TEXT

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Pack and split text segments while preserving order and source locations."""
        segments = [seg for seg in chunking_input.segments if seg.text.strip()]
        if not segments:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config

        # Group consecutive segments into a combined stream while tracking each segment's location
        chunks: list[GeneratedChunk] = []
        buffer_texts: list[str] = []
        buffer_locs = []

        def _flush_buffer() -> None:
            if not buffer_texts:
                return
            combined = "\n\n".join(buffer_texts)
            locs = deduplicate_locations(buffer_locs)
            pieces = split_text_recursively(
                combined,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
            )
            for piece in pieces:
                chunks.append(
                    GeneratedChunk(
                        chunk_index=len(chunks),
                        content=piece,
                        strategy=self.strategy_type,
                        estimated_token_count=counter.count_tokens(piece),
                        token_count_is_exact=counter.is_exact,
                        source_locations=[loc.model_copy(deep=True) for loc in locs],
                        context={"segment_count": len(buffer_texts)},
                    )
                )
            buffer_texts.clear()
            buffer_locs.clear()

        for seg in segments:
            if seg.segment_type == "code_block":
                _flush_buffer()
                code_pieces = split_text_recursively(
                    seg.text,
                    target_tokens=cfg.target_tokens,
                    max_tokens=cfg.max_tokens,
                    overlap_tokens=0,
                    token_counter=counter,
                )
                locs = deduplicate_locations([seg.location])
                for piece in code_pieces:
                    chunks.append(
                        GeneratedChunk(
                            chunk_index=len(chunks),
                            content=piece,
                            strategy=self.strategy_type,
                            estimated_token_count=counter.count_tokens(piece),
                            token_count_is_exact=counter.is_exact,
                            source_locations=locs,
                            context={"segment_type": "code_block"},
                        )
                    )
                continue

            candidate = "\n\n".join([*buffer_texts, seg.text.strip()])
            if buffer_texts and counter.count_tokens(candidate) > cfg.target_tokens:
                _flush_buffer()

            buffer_texts.append(seg.text.strip())
            buffer_locs.append(seg.location)

        _flush_buffer()
        return chunks
