"""Unit tests for Stage 7.3 QueryProcessor, Stage 7.4 RRF, and Stage 7.5 metrics."""

import math
import uuid

import pytest

from app.core.exceptions import RetrievalValidationError
from app.retrieval.evaluation.metrics import (
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.retrieval.query_processor import QueryProcessor
from app.retrieval.rrf import RankedCandidate, ReciprocalRankFuser
from app.retrieval.schemas import RetrievedChunkMetadata


def _meta(chunk_id: uuid.UUID, doc_id: uuid.UUID, ws_id: uuid.UUID) -> RetrievedChunkMetadata:
    return RetrievedChunkMetadata(
        chunk_id=chunk_id,
        document_id=doc_id,
        workspace_id=ws_id,
        chunk_index=0,
        source_file="doc.pdf",
        page_number=1,
        sheet_name=None,
        row_start=None,
        row_end=None,
        section_heading="Sec",
        chunk_type="text",
        token_count=10,
    )


def _cand(
    chunk_id: uuid.UUID,
    *,
    source: str,
    rank: int,
    doc_id: uuid.UUID | None = None,
    ws_id: uuid.UUID | None = None,
    dense_distance: float | None = None,
    dense_similarity: float | None = None,
    bm25_score: float | None = None,
) -> RankedCandidate:
    d_id = doc_id or uuid.uuid4()
    w_id = ws_id or uuid.uuid4()
    return RankedCandidate(
        chunk_id=chunk_id,
        document_id=d_id,
        workspace_id=w_id,
        content=f"content-{chunk_id}",
        metadata=_meta(chunk_id, d_id, w_id),
        source=source,  # type: ignore[arg-type]
        rank=rank,
        dense_distance=dense_distance,
        dense_similarity=dense_similarity,
        bm25_score=bm25_score,
    )


class TestQueryProcessor:
    """Verify query validation and safe normalization."""

    def test_preserves_identifiers_and_validates_bounds(self) -> None:
        qp = QueryProcessor()
        d1 = uuid.uuid4()
        res = qp.process(
            query="  INV-2026-0045 ₹12,50,000 C++  ",
            top_k=5,
            document_ids=[d1, d1],
        )
        assert res.normalized_query == "INV-2026-0045 ₹12,50,000 C++"
        assert res.top_k == 5
        assert res.document_ids == [d1]

        with pytest.raises(RetrievalValidationError):
            qp.process(query="")
        with pytest.raises(RetrievalValidationError):
            qp.process(query="   \t\n ")
        with pytest.raises(RetrievalValidationError):
            qp.process(query="valid", top_k=0)
        with pytest.raises(RetrievalValidationError):
            qp.process(query="valid", top_k=999)


class TestReciprocalRankFuser:
    """Verify exact RRF math, deduplication, tie-breaking, and edge cases."""

    def test_exact_numeric_rrf_scores_and_combination(self) -> None:
        rrf = ReciprocalRankFuser(k=60)
        c1 = uuid.UUID("00000000-0000-0000-0000-000000000001")
        c2 = uuid.UUID("00000000-0000-0000-0000-000000000002")
        c3 = uuid.UUID("00000000-0000-0000-0000-000000000003")

        dense = [
            _cand(c1, source="dense", rank=1, dense_distance=0.1, dense_similarity=0.9),
            _cand(c2, source="dense", rank=2, dense_distance=0.2, dense_similarity=0.8),
        ]
        sparse = [
            _cand(c1, source="sparse", rank=1, bm25_score=4.5),
            _cand(c3, source="sparse", rank=2, bm25_score=3.2),
            _cand(c2, source="sparse", rank=3, bm25_score=2.1),
        ]

        fused = rrf.fuse(dense_results=dense, sparse_results=sparse, top_k=5)
        assert [f.chunk_id for f in fused] == [c1, c2, c3]

        assert fused[0].rrf_score == pytest.approx(2.0 / 61.0, abs=1e-7)
        assert fused[0].dense_rank == 1
        assert fused[0].bm25_rank == 1
        assert fused[0].retrieval_sources == ["dense", "sparse"]

        assert fused[1].rrf_score == pytest.approx((1.0 / 62.0) + (1.0 / 63.0), abs=1e-7)
        assert fused[1].dense_rank == 2
        assert fused[1].bm25_rank == 3

        assert fused[2].rrf_score == pytest.approx(1.0 / 62.0, abs=1e-7)
        assert fused[2].dense_rank is None
        assert fused[2].bm25_rank == 2
        assert fused[2].retrieval_sources == ["sparse"]

    def test_empty_lists_duplicates_top_k_and_ties(self) -> None:
        rrf = ReciprocalRankFuser(k=60)
        assert rrf.fuse(dense_results=[], sparse_results=[], top_k=5) == []

        c_a = uuid.UUID("00000000-0000-0000-0000-00000000000a")
        c_b = uuid.UUID("00000000-0000-0000-0000-00000000000b")

        # Equal RRF score: c_b rank 1 dense only, c_a rank 1 sparse only -> tie broken by chunk_id
        fused_tie = rrf.fuse(
            dense_results=[
                _cand(c_b, source="dense", rank=1),
                _cand(c_b, source="dense", rank=2),  # duplicate in same list ignored
            ],
            sparse_results=[_cand(c_a, source="sparse", rank=1)],
            top_k=1,
        )
        assert len(fused_tie) == 1
        assert fused_tie[0].chunk_id == c_a
        assert fused_tie[0].rrf_score == pytest.approx(1.0 / 61.0, abs=1e-7)

    def test_invalid_rrf_k_and_invalid_rank(self) -> None:
        with pytest.raises(RetrievalValidationError):
            ReciprocalRankFuser(k=0)
        with pytest.raises(RetrievalValidationError):
            ReciprocalRankFuser(k=-5)
        rrf = ReciprocalRankFuser(k=60)
        with pytest.raises(RetrievalValidationError):
            rrf.fuse(
                dense_results=[_cand(uuid.uuid4(), source="dense", rank=0)],
                sparse_results=[],
                top_k=5,
            )


class TestEvaluationMetrics:
    """Verify Recall@K, Precision@K, MRR, and nDCG@K against hand calculations."""

    def test_hand_calculated_metrics(self) -> None:
        c1, c2, c3, c4 = [uuid.uuid4() for _ in range(4)]
        retrieved = [c3, c1, c4, c2]
        relevant = {c1, c2}
        grades = {c1: 2, c2: 1}

        # At K=3: hits in [:3] are {c1} -> Recall=1/2=0.5, Precision=1/3
        assert compute_recall_at_k(retrieved, relevant, 3) == 0.5
        assert compute_precision_at_k(retrieved, relevant, 3) == round(1.0 / 3.0, 6)
        # First relevant is c1 at rank 2 -> RR = 0.5
        assert compute_reciprocal_rank(retrieved, relevant) == 0.5

        # nDCG@3: rels=[0, 2, 0] -> DCG = (2^2 - 1)/log2(3) = 3/log2(3)
        # Ideal top 3: [2, 1, 0] -> IDCG = 3/log2(2) + 1/log2(3)
        expected_dcg = 3.0 / math.log2(3)
        expected_idcg = (3.0 / math.log2(2)) + (1.0 / math.log2(3))
        assert compute_ndcg_at_k(retrieved, grades, 3) == round(
            expected_dcg / expected_idcg, 6
        )

    def test_edge_cases_zero_division_safe(self) -> None:
        c1 = uuid.uuid4()
        assert compute_recall_at_k([], {c1}, 5) == 0.0
        assert compute_recall_at_k([c1], set(), 5) == 0.0
        assert compute_precision_at_k([], {c1}, 5) == 0.0
        assert compute_reciprocal_rank([], {c1}) == 0.0
        assert compute_reciprocal_rank([c1], set()) == 0.0
        assert compute_ndcg_at_k([c1], {}, 5) == 0.0
        assert compute_ndcg_at_k([], {c1: 2}, 5) == 0.0
