"""Centralized registry mapping ChunkStrategyType to BaseChunkingStrategy."""

from app.chunking.base import BaseChunkingStrategy
from app.chunking.schemas import ChunkStrategyType
from app.core.exceptions import (
    ChunkingStrategyNotFoundError,
    ChunkingStrategyRegistrationError,
)


class ChunkingStrategyRegistry:
    """Stores and retrieves registered Phase 5.2 chunking strategies."""

    def __init__(self) -> None:
        self._strategies: dict[ChunkStrategyType, BaseChunkingStrategy] = {}

    def register(
        self, strategy: BaseChunkingStrategy, *, override: bool = False
    ) -> None:
        """Register a strategy for its declared ChunkStrategyType."""
        if not isinstance(strategy, BaseChunkingStrategy):
            raise ChunkingStrategyRegistrationError(
                "Strategy must inherit from BaseChunkingStrategy."
            )

        strategy_type = getattr(strategy, "strategy_type", None)
        if not isinstance(strategy_type, ChunkStrategyType):
            raise ChunkingStrategyRegistrationError(
                "Strategy must declare a valid ChunkStrategyType."
            )

        if not override and strategy_type in self._strategies:
            raise ChunkingStrategyRegistrationError(
                f"Chunking strategy already registered for '{strategy_type.value}'."
            )

        self._strategies[strategy_type] = strategy

    def get_strategy(self, strategy_type: ChunkStrategyType) -> BaseChunkingStrategy:
        """Return the registered strategy for strategy_type or raise explicit error."""
        strategy = self._strategies.get(strategy_type)
        if strategy is None:
            raise ChunkingStrategyNotFoundError(
                f"No chunking strategy registered for '{strategy_type.value}'."
            )
        return strategy

    def has_strategy(self, strategy_type: ChunkStrategyType) -> bool:
        """Return True if a strategy is registered for strategy_type."""
        return strategy_type in self._strategies

    def registered_strategies(self) -> frozenset[ChunkStrategyType]:
        """Return all registered ChunkStrategyTypes."""
        return frozenset(self._strategies.keys())
