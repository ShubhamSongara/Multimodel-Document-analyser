"""Vector validation helpers for Phase 6.1 Gemini embeddings."""

import math
from collections.abc import Sequence
from typing import Any

from app.core.exceptions import EmbeddingValidationError


def validate_embedding_vector(
    values: Any,
    *,
    expected_dimensions: int,
) -> list[float]:
    """Validate that an embedding vector is non-empty, finite, and matches dimensions."""
    if values is None or not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise EmbeddingValidationError("Returned embedding vector is missing or invalid.")

    if len(values) == 0:
        raise EmbeddingValidationError("Returned embedding vector is empty.")

    if len(values) != expected_dimensions:
        raise EmbeddingValidationError(
            f"Embedding dimensionality mismatch: expected {expected_dimensions}, got {len(values)}."
        )

    validated: list[float] = []
    for idx, val in enumerate(values):
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise EmbeddingValidationError(
                f"Embedding value at index {idx} is not a numeric type."
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise EmbeddingValidationError(
                f"Embedding contains non-finite value (NaN/Inf) at index {idx}."
            )
        validated.append(fval)

    return validated
