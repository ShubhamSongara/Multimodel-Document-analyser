"""Token estimation interface and documented heuristic fallback for Phase 5.2."""

import math
import re
from abc import ABC, abstractmethod

_WORD_OR_SYMBOL_RE = re.compile(r"\w+|[^\w\s]")


class TokenCounter(ABC):
    """Abstract token-counting interface for chunk-size enforcement."""

    is_exact: bool = False
    method: str = "abstract"

    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Return token count (exact or estimated) for the given text."""


class EstimatedTokenCounter(TokenCounter):
    """Documented heuristic token estimator (never claims exact BPE token counts).

    Uses ``max(word_and_symbol_count, ceil(len(text) / chars_per_token))`` so dense
    numeric/tabular strings and natural prose are both bounded conservatively without
    downloading external tokenizer models at runtime.
    """

    is_exact: bool = False
    method: str = "heuristic_word_char_estimate"

    def __init__(self, *, chars_per_token: float = 4.0) -> None:
        if chars_per_token <= 0:
            raise ValueError("chars_per_token must be positive.")
        self._chars_per_token = chars_per_token

    def count_tokens(self, text: str) -> int:
        """Estimate token count for non-empty text, returning 0 for empty/whitespace."""
        if not text or not text.strip():
            return 0
        char_estimate = math.ceil(len(text) / self._chars_per_token)
        word_estimate = len(_WORD_OR_SYMBOL_RE.findall(text))
        return max(1, char_estimate, word_estimate)
