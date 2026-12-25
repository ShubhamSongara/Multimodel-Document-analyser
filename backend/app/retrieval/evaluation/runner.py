"""Reproducible comparative evaluation runner for Dense, BM25, and Hybrid+RRF."""

import uuid

from app.retrieval.evaluation.dataset import build_default_evaluation_fixture
from app.retrieval.evaluation.metrics import (
    compute_ndcg_at_k,
    compute_precision_at_k,
    compute_recall_at_k,
    compute_reciprocal_rank,
)
from app.retrieval.evaluation.schemas import (
    EvaluationDataset,
    MethodAggregateMetrics,
    MethodCutoffMetrics,
    QueryEvaluationDetail,
    RetrievalEvaluationReport,
)
from app.retrieval.hybrid_service import HybridRetrievalService
from app.retrieval.service import DenseRetrievalService
from app.retrieval.sparse_service import SparseRetrievalService


class RetrievalEvaluationRunner:
    """Evaluates Dense, BM25, and Hybrid+RRF on identical queries, corpus, and cutoffs."""

    def __init__(
        self,
        *,
        dense_service: DenseRetrievalService,
        sparse_service: SparseRetrievalService,
        hybrid_service: HybridRetrievalService,
    ) -> None:
        self._dense = dense_service
        self._sparse = sparse_service
        self._hybrid = hybrid_service

    def evaluate(
        self,
        *,
        user_id: uuid.UUID,
        dataset: EvaluationDataset,
        k_values: list[int] | None = None,
        retrieval_config: dict[str, object] | None = None,
    ) -> RetrievalEvaluationReport:
        """Run all three retrieval methods over dataset and aggregate metrics."""
        cutoffs = sorted(set(k_values or [1, 3, 5, 10]))
        max_k = max(cutoffs)

        methods = ("dense", "bm25", "hybrid_rrf")
        per_query_details: list[QueryEvaluationDetail] = []
        failed_or_skipped: list[str] = []

        unique_relevant_chunks: set[uuid.UUID] = set()
        for q in dataset.queries:
            unique_relevant_chunks.update(q.expected_relevant_chunk_ids)

        workspace_id = (
            dataset.queries[0].workspace_id
            if dataset.queries
            else uuid.UUID(int=0)
        )

        for method in methods:
            for item in dataset.queries:
                relevant_set = set(item.expected_relevant_chunk_ids)
                try:
                    if method == "dense":
                        resp = self._dense.retrieve(
                            user_id=user_id,
                            workspace_id=item.workspace_id,
                            query=item.query,
                            document_ids=item.document_ids,
                            top_k=max_k,
                        )
                        retrieved_ids = [r.chunk_id for r in resp.results]
                    elif method == "bm25":
                        resp_s = self._sparse.retrieve(
                            user_id=user_id,
                            workspace_id=item.workspace_id,
                            query=item.query,
                            document_ids=item.document_ids,
                            top_k=max_k,
                        )
                        retrieved_ids = [r.chunk_id for r in resp_s.results]
                    else:
                        resp_h = self._hybrid.retrieve(
                            user_id=user_id,
                            workspace_id=item.workspace_id,
                            query=item.query,
                            document_ids=item.document_ids,
                            top_k=max_k,
                        )
                        retrieved_ids = [r.chunk_id for r in resp_h.results]

                    rr = compute_reciprocal_rank(retrieved_ids, relevant_set)
                    recall_map = {
                        k: compute_recall_at_k(retrieved_ids, relevant_set, k)
                        for k in cutoffs
                    }
                    precision_map = {
                        k: compute_precision_at_k(retrieved_ids, relevant_set, k)
                        for k in cutoffs
                    }
                    ndcg_map = {
                        k: compute_ndcg_at_k(retrieved_ids, item.relevance_judgments, k)
                        for k in cutoffs
                    }
                    per_query_details.append(
                        QueryEvaluationDetail(
                            question_id=item.question_id,
                            category=item.category,
                            method=method,
                            retrieved_chunk_ids=retrieved_ids,
                            reciprocal_rank=rr,
                            recall_by_k=recall_map,
                            precision_by_k=precision_map,
                            ndcg_by_k=ndcg_map,
                        )
                    )
                except Exception as exc:
                    failed_or_skipped.append(f"{method}:{item.question_id}:{exc.__class__.__name__}")
                    per_query_details.append(
                        QueryEvaluationDetail(
                            question_id=item.question_id,
                            category=item.category,
                            method=method,
                            retrieved_chunk_ids=[],
                            reciprocal_rank=0.0,
                            recall_by_k={k: 0.0 for k in cutoffs},
                            precision_by_k={k: 0.0 for k in cutoffs},
                            ndcg_by_k={k: 0.0 for k in cutoffs},
                            error=str(exc),
                        )
                    )

        method_aggregates: list[MethodAggregateMetrics] = []
        for method in methods:
            rows = [d for d in per_query_details if d.method == method]
            ok_rows = [d for d in rows if d.error is None]
            n = len(ok_rows)
            mrr = round(sum(d.reciprocal_rank for d in ok_rows) / n, 6) if n else 0.0
            cutoff_list = []
            for k in cutoffs:
                mean_r = round(sum(d.recall_by_k[k] for d in ok_rows) / n, 6) if n else 0.0
                mean_p = round(sum(d.precision_by_k[k] for d in ok_rows) / n, 6) if n else 0.0
                mean_n = round(sum(d.ndcg_by_k[k] for d in ok_rows) / n, 6) if n else 0.0
                cutoff_list.append(
                    MethodCutoffMetrics(
                        k=k,
                        mean_recall_at_k=mean_r,
                        mean_precision_at_k=mean_p,
                        mean_ndcg_at_k=mean_n,
                    )
                )
            method_aggregates.append(
                MethodAggregateMetrics(
                    method=method,
                    queries_evaluated=n,
                    queries_failed=len(rows) - n,
                    mrr=mrr,
                    cutoff_metrics=cutoff_list,
                )
            )

        return RetrievalEvaluationReport(
            dataset_version=dataset.dataset_version,
            workspace_id=workspace_id,
            total_queries=len(dataset.queries),
            total_relevant_chunks=len(unique_relevant_chunks),
            k_values=cutoffs,
            retrieval_config=retrieval_config or {},
            failed_or_skipped_queries=failed_or_skipped,
            method_aggregates=method_aggregates,
            per_query_details=per_query_details,
        )


def format_evaluation_markdown(report: RetrievalEvaluationReport, *, k: int = 5) -> str:
    """Format a reproducible Markdown summary table at cutoff k."""
    lines = [
        f"# Retrieval Evaluation Report (Dataset v{report.dataset_version})",
        f"- Queries: {report.total_queries} | Relevant Chunks: {report.total_relevant_chunks}",
        f"- Cutoff K: {k} | Reranker: {report.reranker_status}",
        "",
        f"| Method | Recall@{k} | Precision@{k} | MRR | nDCG@{k} |",
        "|---|---|---|---|---|",
    ]
    for agg in report.method_aggregates:
        cm = next((c for c in agg.cutoff_metrics if c.k == k), None)
        r_val = f"{cm.mean_recall_at_k:.4f}" if cm else "N/A"
        p_val = f"{cm.mean_precision_at_k:.4f}" if cm else "N/A"
        n_val = f"{cm.mean_ndcg_at_k:.4f}" if cm else "N/A"
        lines.append(f"| {agg.method} | {r_val} | {p_val} | {agg.mrr:.4f} | {n_val} |")
    return "\n".join(lines)


__all__ = [
    "RetrievalEvaluationRunner",
    "build_default_evaluation_fixture",
    "format_evaluation_markdown",
]
