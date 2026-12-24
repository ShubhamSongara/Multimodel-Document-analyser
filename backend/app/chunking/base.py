"""Common interface and standardized input contract for Phase 5.2 chunking strategies."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

from app.chunking.config import ChunkingConfig
from app.chunking.schemas import ChunkStrategyType, GeneratedChunk
from app.chunking.tokenizer import TokenCounter
from app.cleaning.schemas import CleanedDocument
from app.extraction.schemas import ExtractedTable, TextSegment


@dataclass(frozen=True, slots=True)
class ChunkingInput:
    """Standardized input passed to every Phase 5.2 chunking strategy."""

    cleaned_document: CleanedDocument
    segments: list[TextSegment] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    config: ChunkingConfig = field(default_factory=ChunkingConfig)
    token_counter: TokenCounter | None = None


class BaseChunkingStrategy(ABC):
    """Abstract base class that all seven Phase 5.2 chunking strategies implement."""

    strategy_type: ClassVar[ChunkStrategyType]

    @abstractmethod
    def chunk(self, chunking_input: ChunkingInput) -> list[GeneratedChunk]:
        """Split cleaned content elements into ordered GeneratedChunk instances."""
