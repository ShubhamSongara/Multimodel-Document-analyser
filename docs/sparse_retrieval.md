# Phase 7 — Stage 7.2: Sparse Retrieval (BM25)

## Overview

Stage 7.2 implements **BM25 keyword-based sparse retrieval** over canonical document chunks stored in PostgreSQL (`document_chunks`). It complements Stage 7.1 dense retrieval by enabling exact lexical matching for technical terms (`C++`, `C#`, `FastAPI`), identifiers (`INV-2026-0045`, `API-123`, `gemini-embedding-001`), financial figures (`₹12,50,000`, `98.75%`), dates (`2026-12-25`), and rare keywords—without calling Gemini embeddings or ChromaDB.

---

## BM25 Algorithm & Scoring

`BM25Index` (`backend/app/retrieval/bm25_index.py`) implements Okapi BM25 with Lucene-style non-negative IDF:

```text
IDF(q_i) = ln(1 + (N - n(q_i) + 0.5) / (n(q_i) + 0.5))

BM25(D, Q) = sum_i IDF(q_i) * [f(q_i, D) * (k1 + 1)]
                              / [f(q_i, D) + k1 * (1 - b + b * |D| / avgdl)]
```

- `k1` (`BM25_K1`, default `1.5`): Controls term-frequency saturation.
- `b` (`BM25_B`, default `0.75`): Controls document-length normalization.
- **Non-negative IDF:** Unlike raw Robertson-Sparck Jones IDF, `ln(1 + ...)` guarantees `IDF > 0` even on small workspace corpora where a term appears in more than half of the chunks.
- **Deterministic tie-breaking:** Results are sorted by `(-bm25_score, str(chunk_id))`.
- **Non-matching queries:** Terms absent from the corpus contribute `0.0`; if no query terms match any chunk, an empty result list (`[]`) is returned.

---

## Tokenization & Preprocessing (`BM25Tokenizer`)

`BM25Tokenizer` (`backend/app/retrieval/tokenizer.py`) applies identical preprocessing to indexed chunks and user queries:

1. Unicode `NFC` normalization and lowercasing.
2. Preserves technical expressions: `C++`, `C#`, `F#`.
3. Preserves hyphenated, dotted, and underscored identifiers/dates: `INV-2026-0045`, `API-123`, `gemini-embedding-001`, `2026-12-25`.
4. Preserves percentages (`98.75%`) and comma-grouped/currency numbers (`12,50,000` -> `1250000`; `₹12,50,000` -> `₹1250000` and `1250000`).
5. Preserves standard Unicode words without stemming, lemmatization, or aggressive stopword removal.
6. Original stored `DocumentChunk.content` is never modified.

---

## Index Architecture & Lifecycle (`BM25WorkspaceIndexManager`)

- **Canonical source:** PostgreSQL `document_chunks` joined with `documents` where `status == 'COMPLETED'` and `vector_sync_status != 'DELETE_PENDING'`.
- **Workspace isolation:** Each workspace gets its own `BM25Index` stored in a thread-safe bounded LRU cache (`BM25_MAX_CACHED_WORKSPACES`, default `64`).
- **Stale detection & freshness:** Before serving a cached index, the manager computes a lightweight PostgreSQL fingerprint of eligible documents (`id`, `processing_generation`, `status`, `vector_sync_status`, `updated_at`) and chunk aggregates (`count`, `max(created_at)`). Any document upload, reprocessing, deletion, or workspace deletion automatically triggers a deterministic rebuild.
- **Explicit invalidation:** `DocumentService.delete_document`, `WorkspaceService.delete_workspace`, and `VectorSyncService.index_document_chunks` also invalidate the workspace cache entry immediately.
- **Atomic rebuilds:** New indexes are built in a local variable before swapping into the cache; failed builds raise `BM25IndexError` (`500`) without corrupting an existing cached index.
- **Document subset filtering:** When `document_ids` is supplied, BM25 uses workspace-level IDF statistics while restricting scored and returned chunks to the authorized `document_ids`.

---

## API Contract

- **Endpoint:** `POST /api/v1/workspaces/{workspace_id}/retrieve/sparse`
- **Auth:** Bearer JWT (`get_current_user`), workspace ownership enforced (`404` if missing/unauthorized), document ownership & eligibility enforced (`404` / `409`).
- **Request (`SparseRetrievalRequest`):** `query` (non-blank string), optional `document_ids`, optional `top_k`.
- **Response (`SparseRetrievalResponse`):** `workspace_id`, `query`, `top_k`, `total_results`, `scoring_algorithm="okapi_bm25"`, `bm25_k1`, `bm25_b`, `score_definition`, `results` (`rank`, `chunk_id`, `content`, `bm25_score`, `metadata`).
