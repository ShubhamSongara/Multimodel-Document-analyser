"""Strategy 6: Image chunking combining OCR text and Gemini Vision descriptions."""

from typing import Any, ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._utils import (
    deduplicate_locations,
    resolve_token_counter,
    split_text_recursively,
)


class ImageMultimodalChunkingStrategy(BaseChunkingStrategy):
    """Combines cleaned OCR text and visual descriptions while preserving image context."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.IMAGE_MULTIMODAL

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Generate multimodal image chunks without re-running OCR or Vision."""
        ocr_segments = [
            seg
            for seg in chunking_input.segments
            if seg.segment_type != "visual_description" and seg.text.strip()
        ]
        vision_segments = [
            seg
            for seg in chunking_input.segments
            if seg.segment_type == "visual_description" and seg.text.strip()
        ]

        if not ocr_segments and not vision_segments:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config

        ocr_text = "\n".join(seg.text.strip() for seg in ocr_segments)
        vision_text = "\n\n".join(seg.text.strip() for seg in vision_segments)
        all_locs = deduplicate_locations(
            [seg.location for seg in [*vision_segments, *ocr_segments]]
        )

        meta = chunking_input.cleaned_document.metadata
        base_context: dict[str, Any] = {
            "has_ocr": bool(ocr_text),
            "has_visual_description": bool(vision_text),
            "image_format": meta.get("image_format"),
            "width": meta.get("width"),
            "height": meta.get("height"),
        }

        if vision_text and not ocr_text:
            pieces = split_text_recursively(
                vision_text,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix="Visual Description:",
            )
            return [
                GeneratedChunk(
                    chunk_index=idx,
                    content=piece,
                    strategy=self.strategy_type,
                    estimated_token_count=counter.count_tokens(piece),
                    token_count_is_exact=counter.is_exact,
                    source_locations=[loc.model_copy(deep=True) for loc in all_locs],
                    context=dict(base_context),
                )
                for idx, piece in enumerate(pieces)
            ]

        if ocr_text and not vision_text:
            pieces = split_text_recursively(
                ocr_text,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix="OCR Text:",
            )
            return [
                GeneratedChunk(
                    chunk_index=idx,
                    content=piece,
                    strategy=self.strategy_type,
                    estimated_token_count=counter.count_tokens(piece),
                    token_count_is_exact=counter.is_exact,
                    source_locations=[loc.model_copy(deep=True) for loc in all_locs],
                    context=dict(base_context),
                )
                for idx, piece in enumerate(pieces)
            ]

        # Both visual description and OCR text exist
        combined = f"Visual Description:\n{vision_text}\n\nOCR Text:\n{ocr_text}"
        if counter.count_tokens(combined) <= cfg.max_tokens:
            return [
                GeneratedChunk(
                    chunk_index=0,
                    content=combined,
                    strategy=self.strategy_type,
                    estimated_token_count=counter.count_tokens(combined),
                    token_count_is_exact=counter.is_exact,
                    source_locations=all_locs,
                    context=base_context,
                )
            ]

        # Long OCR text: retain visual description context on every OCR chunk
        vision_prefix = f"Visual Description:\n{vision_text}\n\nOCR Text:"
        if counter.count_tokens(vision_prefix) >= cfg.max_tokens // 2:
            # Visual description itself is large; emit it first, then chunk OCR with summary
            vision_pieces = split_text_recursively(
                vision_text,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix="Visual Description:",
            )
            chunks: list[GeneratedChunk] = []
            for piece in vision_pieces:
                chunks.append(
                    GeneratedChunk(
                        chunk_index=len(chunks),
                        content=piece,
                        strategy=self.strategy_type,
                        estimated_token_count=counter.count_tokens(piece),
                        token_count_is_exact=counter.is_exact,
                        source_locations=deduplicate_locations(
                            [seg.location for seg in vision_segments]
                        ),
                        context={**base_context, "part": "visual_description"},
                    )
                )
            ocr_pieces = split_text_recursively(
                ocr_text,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix="OCR Text (associated with visual description):",
            )
            ocr_locs = deduplicate_locations([seg.location for seg in ocr_segments])
            for piece in ocr_pieces:
                chunks.append(
                    GeneratedChunk(
                        chunk_index=len(chunks),
                        content=piece,
                        strategy=self.strategy_type,
                        estimated_token_count=counter.count_tokens(piece),
                        token_count_is_exact=counter.is_exact,
                        source_locations=[loc.model_copy(deep=True) for loc in ocr_locs],
                        context={
                            **base_context,
                            "part": "ocr_text",
                            "visual_description": vision_text,
                        },
                    )
                )
            return chunks

        pieces = split_text_recursively(
            ocr_text,
            target_tokens=cfg.target_tokens,
            max_tokens=cfg.max_tokens,
            overlap_tokens=cfg.overlap_tokens,
            token_counter=counter,
            prefix=vision_prefix,
        )
        return [
            GeneratedChunk(
                chunk_index=idx,
                content=piece,
                strategy=self.strategy_type,
                estimated_token_count=counter.count_tokens(piece),
                token_count_is_exact=counter.is_exact,
                source_locations=[loc.model_copy(deep=True) for loc in all_locs],
                context=dict(base_context),
            )
            for idx, piece in enumerate(pieces)
        ]
