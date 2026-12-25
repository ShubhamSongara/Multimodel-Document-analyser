"""Deterministic retrieval evaluation metrics: Recall@K, Precision@K, MRR, nDCG@K."""

import math
import uuid


def compute_recall_at_k(
    retrieved_ids: list[uuid.UUID],
    relevant_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Compute Recall@K = |retrieved[:k] & relevant| / |relevant|.

    Returns 0.0 safely when relevant_ids is empty.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    if not relevant_ids:
        return 0.0
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return round(hits / len(relevant_ids), 6)


def compute_precision_at_k(
    retrieved_ids: list[uuid.UUID],
    relevant_ids: set[uuid.UUID],
    k: int,
) -> float:
    """Compute Precision@K = |retrieved[:k] & relevant| / k.

    Uses fixed denominator k consistently even when fewer than k results are returned.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    top_k = retrieved_ids[:k]
    hits = sum(1 for cid in top_k if cid in relevant_ids)
    return round(hits / k, 6)


def compute_reciprocal_rank(
    retrieved_ids: list[uuid.UUID],
    relevant_ids: set[uuid.UUID],
) -> float:
    """Compute 1 / rank of first relevant result (1-based), or 0.0 if none found."""
    if not relevant_ids:
        return 0.0
    for rank, cid in enumerate(retrieved_ids, start=1):
        if cid in relevant_ids:
            return round(1.0 / rank, 6)
    return 0.0


def compute_ndcg_at_k(
    retrieved_ids: list[uuid.UUID],
    relevance_grades: dict[uuid.UUID, int],
    k: int,
) -> float:
    """Compute nDCG@K using DCG@K = sum_{i=1..K} (2^rel_i - 1) / log2(i + 1).

    Returns 0.0 safely when ideal DCG@K is 0.
    """
    if k < 1:
        raise ValueError("k must be >= 1.")
    if not relevance_grades:
        return 0.0

    dcg = 0.0
    for idx, cid in enumerate(retrieved_ids[:k], start=1):
        rel = max(0, int(relevance_grades.get(cid, 0)))
        if rel > 0:
            dcg += ((2**rel) - 1) / math.log2(idx + 1)

    ideal_rels = sorted((max(0, int(r)) for r in relevance_grades.values()), reverse=True)[:k]
    idcg = 0.0
    for idx, rel in enumerate(ideal_rels, start=1):
        if rel > 0:
            idcg += ((2**rel) - 1) / math.log2(idx + 1)

    if idcg <= 0.0:
        return 0.0
    return round(dcg / idcg, 6)
