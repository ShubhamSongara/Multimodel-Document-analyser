"""Okapi BM25 inverted/corpus index over canonical DocumentChunk records."""

import math
import uuid
from collections import Counter
from dataclasses import dataclass

from app.core.exceptions import BM25IndexError
from app.retrieval.tokenizer import BM25Tokenizer


@dataclass(frozen=True, slots=True)
class IndexedChunkEntry:
    """Canonical chunk snapshot stored inside a workspace BM25 index."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    chunk_index: int
    content: str
    source_file: str
    page_number: int | None
    sheet_name: str | None
    row_start: int | None
    row_end: int | None
    section_heading: str | None
    chunk_type: str
    token_count: int


@dataclass(frozen=True, slots=True)
class BM25SearchHit:
    """Single scored hit returned by BM25Index.search."""

    entry: IndexedChunkEntry
    score: float


class BM25Index:
    """In-memory Okapi BM25 index with Lucene non-negative IDF and deterministic ranking.

    Formula:
        IDF(q_i) = ln(1 + (N - n(q_i) + 0.5) / (n(q_i) + 0.5))
        BM25(D, Q) = sum_i IDF(q_i) * [f(q_i, D) * (k1 + 1)]
                                       / [f(q_i, D) + k1 * (1 - b + b * |D| / avgdl)]
    """

    def __init__(
        self,
        entries: list[IndexedChunkEntry],
        *,
        tokenizer: BM25Tokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not math.isfinite(k1) or k1 <= 0.0:
            raise BM25IndexError("BM25 k1 must be a finite positive number.")
        if not math.isfinite(b) or b < 0.0 or b > 1.0:
            raise BM25IndexError("BM25 b must be a finite number in [0.0, 1.0].")

        self.k1 = float(k1)
        self.b = float(b)
        self._tokenizer = tokenizer or BM25Tokenizer()

        # Deduplicate by chunk_id while preserving deterministic order
        seen_ids: set[uuid.UUID] = set()
        deduped_entries: list[IndexedChunkEntry] = []
        for entry in entries:
            if not entry.content or not entry.content.strip():
                raise BM25IndexError(f"Chunk {entry.chunk_id} is missing content.")
            if not entry.source_file or not entry.source_file.strip():
                raise BM25IndexError(f"Chunk {entry.chunk_id} is missing source_file metadata.")
            if entry.chunk_id in seen_ids:
                continue
            seen_ids.add(entry.chunk_id)
            deduped_entries.append(entry)

        self._entries: list[IndexedChunkEntry] = deduped_entries
        self._corpus_size: int = len(deduped_entries)
        self._doc_lengths: list[int] = []
        self._term_freqs: list[Counter[str]] = []
        self._postings: dict[str, list[int]] = {}
        self._idf: dict[str, float] = {}

        total_length = 0
        doc_freqs: Counter[str] = Counter()

        for doc_idx, entry in enumerate(deduped_entries):
            tokens = self._tokenizer.tokenize(entry.content)
            tf = Counter(tokens)
            doc_len = len(tokens)
            self._doc_lengths.append(doc_len)
            self._term_freqs.append(tf)
            total_length += doc_len
            for term in tf:
                doc_freqs[term] += 1
                self._postings.setdefault(term, []).append(doc_idx)

        self._avgdl: float = (
            total_length / self._corpus_size if self._corpus_size > 0 else 0.0
        )

        for term, df in doc_freqs.items():
            self._idf[term] = math.log(
                1.0 + (self._corpus_size - df + 0.5) / (df + 0.5)
            )

    @property
    def corpus_size(self) -> int:
        """Return total number of unique chunks in this index."""
        return self._corpus_size

    @property
    def avgdl(self) -> float:
        """Return average tokenized document length across the indexed corpus."""
        return self._avgdl

    def search(
        self,
        query: str,
        *,
        top_k: int,
        document_ids: set[uuid.UUID] | None = None,
        sheet_name: str | None = None,
    ) -> list[BM25SearchHit]:
        """Score matching chunks using Okapi BM25 and return top-k hits."""
        if top_k < 1:
            raise BM25IndexError("top_k must be a positive integer.")
        if self._corpus_size == 0 or self._avgdl <= 0.0:
            return []

        query_tokens = self._tokenizer.tokenize(query)
        if not query_tokens:
            return []

        query_term_counts = Counter(query_tokens)
        scores_by_doc_idx: dict[int, float] = {}

        for term, qtf in query_term_counts.items():
            idf = self._idf.get(term)
            if idf is None or idf <= 0.0:
                continue
            posting_list = self._postings.get(term)
            if not posting_list:
                continue

            for doc_idx in posting_list:
                entry = self._entries[doc_idx]
                if document_ids is not None and entry.document_id not in document_ids:
                    continue
                if sheet_name is not None and entry.sheet_name != sheet_name:
                    continue
                tf = self._term_freqs[doc_idx][term]
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                term_score = idf * ((tf * (self.k1 + 1.0)) / denom) * qtf
                scores_by_doc_idx[doc_idx] = scores_by_doc_idx.get(doc_idx, 0.0) + term_score

        if not scores_by_doc_idx:
            return []

        ranked = sorted(
            scores_by_doc_idx.items(),
            key=lambda item: (-item[1], str(self._entries[item[0]].chunk_id)),
        )[:top_k]

        return [
            BM25SearchHit(
                entry=self._entries[doc_idx],
                score=round(score, 6),
            )
            for doc_idx, score in ranked
            if score > 0.0
        ]
