# Phase 7 — Stages 7.3, 7.4 & 7.5: Hybrid Retrieval, RRF, and Evaluation

## 1. Hybrid Retrieval (Stage 7.3)
- **Endpoint:** `POST /api/v1/workspaces/{workspace_id}/retrieve/hybrid`
- **Query Processing (`QueryProcessor`):** Validates non-blank queries, `top_k` bounds (`1..RETRIEVAL_MAX_TOP_K`), and deduplicates `document_ids` while preserving technical identifiers (`C++`, `INV-2026-0045`, `₹12,50,000`, `98.75%`).
- **Authorized Scope:** `HybridRetrievalService` validates workspace ownership and optional document ownership/eligibility in PostgreSQL before invoking either `DenseRetrievalService` or `SparseRetrievalService`. Both branches receive the exact same authorized scope.
- **Failure Policy:** Strict by default (`allow_partial=False`): if either branch fails, the error is surfaced rather than returning incomplete results as complete. When `allow_partial=True` is explicitly set and one branch succeeds, `is_partial=True`, `completed_branches`, `failed_branches`, and `warnings` are returned; if both fail, an error is raised.

## 2. Reciprocal Rank Fusion (Stage 7.4)
- **Component:** `ReciprocalRankFuser(k=60)` (`RRF_K`, configurable integer `>= 1`).
- **Formula:** `RRF(d) = sum_{r in lists} 1 / (k + rank_r(d))` with 1-based ranks.
- **Properties:** Scale-independent across cosine similarity and BM25 scores, deduplicates by `chunk_id`, preserves dense/sparse ranks and original scores, sorts deterministically by `(-rrf_score, str(chunk_id))`.

## 3. Optional Reranker
- Intentionally **not implemented** (`reranker_enabled=False`) per Stage 7.4 guidance because no local reranker exists and external paid APIs are unnecessary.

## 4. Retrieval Evaluation (Stage 7.5)
- **Dataset (`v1.0.0`):** Grounded multi-document corpus and 9-category query set in `app/retrieval/evaluation/dataset.py`.
- **Metrics (`app/retrieval/evaluation/metrics.py`):**
  - `Recall@K` (`|retrieved[:K] & relevant| / |relevant|`)
  - `Precision@K` (`|retrieved[:K] & relevant| / K`, fixed denominator `K`)
  - `MRR` (`mean(1 / rank_of_first_relevant)`)
  - `nDCG@K` (`DCG@K / IDCG@K` using `(2^rel - 1) / log2(i + 1)`)
- **Runner (`RetrievalEvaluationRunner`):** Evaluates Dense, BM25, and Hybrid+RRF over the same corpus, queries, and cutoffs (`[1, 3, 5, 10]`).
