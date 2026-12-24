"""Strategy 7: PDF page-aware chunking with section context."""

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
class _PageSectionGroup:
    page_number: int | None
    section: str | None
    texts: list[str] = field(default_factory=list)
    locations: list[SourceLocation | None] = field(default_factory=list)


class PdfPageAwareChunkingStrategy(BaseChunkingStrategy):
    """Chunks PDF segments while respecting page boundaries and carrying section context."""

    strategy_type: ClassVar[ChunkStrategyType] = ChunkStrategyType.PDF_PAGE_AWARE

    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Group PDF segments by (page_number, section) and split oversized pages."""
        segments = [seg for seg in chunking_input.segments if seg.text.strip()]
        if not segments:
            return []

        counter = resolve_token_counter(chunking_input.token_counter)
        cfg = chunking_input.config

        groups: list[_PageSectionGroup] = []
        current_section: str | None = None

        for seg in segments:
            page_num = seg.location.page_number if seg.location is not None else None
            is_heading = seg.segment_type == "heading" or (
                seg.location is not None and seg.location.heading_level is not None
            )

            if is_heading:
                current_section = seg.text.strip().lstrip("#").strip() or seg.text.strip()
                continue

            seg_section = (
                seg.location.section
                if seg.location is not None and seg.location.section is not None
                else current_section
            )
            if seg.location is not None and seg.location.section is not None:
                current_section = seg.location.section

            if (
                groups
                and groups[-1].page_number == page_num
                and groups[-1].section == seg_section
            ):
                groups[-1].texts.append(seg.text.strip())
                groups[-1].locations.append(seg.location)
            else:
                groups.append(
                    _PageSectionGroup(
                        page_number=page_num,
                        section=seg_section,
                        texts=[seg.text.strip()],
                        locations=[seg.location],
                    )
                )

        chunks: list[GeneratedChunk] = []
        for group in groups:
            prefix = f"Section: {group.section}" if group.section else ""
            body = "\n\n".join(group.texts)
            locs = deduplicate_locations(group.locations)

            pieces = split_text_recursively(
                body,
                target_tokens=cfg.target_tokens,
                max_tokens=cfg.max_tokens,
                overlap_tokens=cfg.overlap_tokens,
                token_counter=counter,
                prefix=prefix,
            )

            for piece in pieces:
                page_numbers = sorted(
                    {
                        loc.page_number
                        for loc in locs
                        if loc.page_number is not None
                    }
                )
                chunks.append(
                    GeneratedChunk(
                        chunk_index=len(chunks),
                        content=piece,
                        strategy=self.strategy_type,
                        estimated_token_count=counter.count_tokens(piece),
                        token_count_is_exact=counter.is_exact,
                        source_locations=[loc.model_copy(deep=True) for loc in locs],
                        context={
                            "page_numbers": page_numbers,
                            "section": group.section,
                        },
                    )
                )

        return chunks
