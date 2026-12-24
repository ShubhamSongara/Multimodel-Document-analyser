"""Factory for building the default Phase 5.2 ChunkingStrategyRegistry."""

from app.chunking.registry import ChunkingStrategyRegistry
from app.chunking.strategies import (
    CsvRowGroupChunkingStrategy,
    ExcelSheetChunkingStrategy,
    HeadingAwareChunkingStrategy,
    ImageMultimodalChunkingStrategy,
    PdfPageAwareChunkingStrategy,
    RecursiveTextChunkingStrategy,
    TableAwareChunkingStrategy,
)


def create_default_chunking_registry() -> ChunkingStrategyRegistry:
    """Create and populate a ChunkingStrategyRegistry with all seven Phase 5.2 strategies."""
    registry = ChunkingStrategyRegistry()
    registry.register(RecursiveTextChunkingStrategy())
    registry.register(HeadingAwareChunkingStrategy())
    registry.register(TableAwareChunkingStrategy())
    registry.register(ExcelSheetChunkingStrategy())
    registry.register(CsvRowGroupChunkingStrategy())
    registry.register(ImageMultimodalChunkingStrategy())
    registry.register(PdfPageAwareChunkingStrategy())
    return registry
