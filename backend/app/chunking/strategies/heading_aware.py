"""Strategy 2: Heading-aware chunking preserving section hierarchy."""

from dataclasses import dataclass, field
from typing import ClassVar

from app.chunking.base import BaseChunkingStrategy, ChunkingInput
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.strategies._utils import (
    deduplicate_locations,
    resolve_token_counter,
    split_text_recursively,
)
from app.extraction.schemas import SourceLocation


@dataclass
class _SectionBucket:
    heading: str | None
    heading_level: int | None
    hierarchy: list[str]
    texts: list[str] = field(default_factory=list)
    locations: list[SourceLocation | None] = field(default_factory=list)


class HeadingAwareChunkingStrategy(BaseChunkingStrategy):
    """Groups content by heading hierarchy and retains heading context across splits."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.HEADING_AWARE

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Group segments into sections by heading and split oversized sections."""
        segments = [seg for seg in chunking_input.segments if seg.text.strip()]
        if not segments:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config

        heading_stack: list[tuple[int, str]] = []
        buckets: list[_SectionBucket] = []
        current_bucket: _SectionBucket | None = None

        for seg in segments:
            is_heading = seg.segment_type == "heading" or (
                seg.location is not None and seg.location.heading_level is not None
            )

            if is_heading:
                level = (
                    seg.location.heading_level
                    if seg.location is not None and seg.location.heading_level is not None
                    else 1
                )
                title = seg.text.strip().lstrip("#").strip() or seg.text.strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))

                current_bucket = _SectionBucket(
                    heading=title,
                    heading_level=level,
                    hierarchy=[h_title for _, h_title in heading_stack],
                    locations=[seg.location],
                )
                buckets.append(current_bucket)
                continue

            if current_bucket is None:
                section_name = (
                    seg.location.section if seg.location is not None else None
                )
                current_bucket = _SectionBucket(
                    heading=section_name,
                    heading_level=None,
                    hierarchy=[section_name] if section_name else [],
                )
                buckets.append(current_bucket)

            current_bucket.texts.append(seg.text.strip())
            current_bucket.locations.append(seg.location)

        chunks: list[GeneratedChunk] = []
        for bucket in buckets:
            if not bucket.texts:
                # Empty section: skip emitting empty body chunk if no body text exists
                continue

            prefix = " > ".join(bucket.hierarchy) if bucket.hierarchy else ""
            body = "\n\n".join(bucket.texts)
            locs = deduplicate_locations(bucket.locations)

            pieces = split_text_recursively(
                body,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix=prefix,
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
                        context={
                            "heading": bucket.heading,
                            "heading_level": bucket.heading_level,
                            "heading_hierarchy": list(bucket.hierarchy),
                            "section": bucket.heading,
                        },
                    )
                )

        return chunks
