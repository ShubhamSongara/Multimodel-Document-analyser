"""Phase 7 Stage 7.4 Reciprocal Rank Fusion (RRF) ranking component."""

import uuid
from dataclasses import dataclass
from typing import Literal

from app.core.exceptions import RetrievalValidationError
from app.retrieval.schemas import RetrievedChunkMetadata

RetrievalSourceName = Literal["dense", "sparse"]


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    """Normalized retrieval hit from a single retrieval branch (dense or sparse)."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    content: str
    metadata: RetrievedChunkMetadata
    source: RetrievalSourceName
    rank: int
    dense_distance: float | None = None
    dense_similarity: float | None = None
    bm25_score: float | None = None


@dataclass(frozen=True, slots=True)
class FusedResult:
    """Single chunk after Reciprocal Rank Fusion across dense and sparse lists."""

    final_rank: int
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    content: str
    metadata: RetrievedChunkMetadata
    dense_rank: int | None
    dense_distance: float | None
    dense_similarity: float | None
    bm25_rank: int | None
    bm25_score: float | None
    rrf_score: float
    retrieval_sources: list[RetrievalSourceName]


class ReciprocalRankFuser:
    """Scale-independent Reciprocal Rank Fusion (RRF) ranker.

    Formula:
        RRF(d) = sum_{r in lists} 1 / (k + rank_r(d))
    where rank_r(d) is the 1-based position of chunk d in retrieval list r.
    """

    def __init__(self, *, k: int = 60) -> None:
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise RetrievalValidationError("RRF smoothing constant k must be an integer >= 1.")
        self.k = k

    def fuse(
        self,
        *,
        dense_results: list[RankedCandidate],
        sparse_results: list[RankedCandidate],
        top_k: int,
    ) -> list[FusedResult]:
        """Fuse dense and sparse ranked lists into a deduplicated top-k RRF ranking."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise RetrievalValidationError("top_k must be a positive integer.")

        merged: dict[uuid.UUID, dict[str, object]] = {}

        def _ingest(
            candidates: list[RankedCandidate], expected_source: RetrievalSourceName
        ) -> None:
            seen_in_list: set[uuid.UUID] = set()
            for candidate in candidates:
                if candidate.rank < 1:
                    raise RetrievalValidationError(
                        f"Candidate chunk {candidate.chunk_id} has invalid 1-based rank "
                        f"{candidate.rank}."
                    )
                if candidate.source != expected_source:
                    raise RetrievalValidationError(
                        f"Expected source '{expected_source}', got '{candidate.source}'."
                    )
                if candidate.chunk_id in seen_in_list:
                    continue
                seen_in_list.add(candidate.chunk_id)

                contribution = 1.0 / (self.k + candidate.rank)
                bucket = merged.get(candidate.chunk_id)
                if bucket is None:
                    bucket = {
                        "chunk_id": candidate.chunk_id,
                        "document_id": candidate.document_id,
                        "workspace_id": candidate.workspace_id,
                        "content": candidate.content,
                        "metadata": candidate.metadata,
                        "dense_rank": None,
                        "dense_distance": None,
                        "dense_similarity": None,
                        "bm25_rank": None,
                        "bm25_score": None,
                        "rrf_score": 0.0,
                        "sources": [],
                    }
                    merged[candidate.chunk_id] = bucket

                bucket["rrf_score"] = float(bucket["rrf_score"]) + contribution  # type: ignore[arg-type]
                sources = bucket["sources"]
                assert isinstance(sources, list)
                sources.append(expected_source)

                if expected_source == "dense":
                    bucket["dense_rank"] = candidate.rank
                    bucket["dense_distance"] = candidate.dense_distance
                    bucket["dense_similarity"] = candidate.dense_similarity
                else:
                    bucket["bm25_rank"] = candidate.rank
                    bucket["bm25_score"] = candidate.bm25_score

        _ingest(dense_results, "dense")
        _ingest(sparse_results, "sparse")

        if not merged:
            return []

        ordered = sorted(
            merged.values(),
            key=lambda item: (-float(item["rrf_score"]), str(item["chunk_id"])),  # type: ignore[arg-type]
        )[:top_k]

        fused: list[FusedResult] = []
        for idx, item in enumerate(ordered, start=1):
            fused.append(
                FusedResult(
                    final_rank=idx,
                    chunk_id=item["chunk_id"],  # type: ignore[arg-type]
                    document_id=item["document_id"],  # type: ignore[arg-type]
                    workspace_id=item["workspace_id"],  # type: ignore[arg-type]
                    content=item["content"],  # type: ignore[arg-type]
                    metadata=item["metadata"],  # type: ignore[arg-type]
                    dense_rank=item["dense_rank"],  # type: ignore[arg-type]
                    dense_distance=item["dense_distance"],  # type: ignore[arg-type]
                    dense_similarity=item["dense_similarity"],  # type: ignore[arg-type]
                    bm25_rank=item["bm25_rank"],  # type: ignore[arg-type]
                    bm25_score=item["bm25_score"],  # type: ignore[arg-type]
                    rrf_score=round(float(item["rrf_score"]), 8),  # type: ignore[arg-type]
                    retrieval_sources=list(item["sources"]),  # type: ignore[arg-type]
                )
            )
        return fused
