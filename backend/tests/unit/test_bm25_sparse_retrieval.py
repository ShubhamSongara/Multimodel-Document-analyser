"""Unit tests for Stage 7.2 BM25 tokenization and scoring."""

import uuid

import pytest

from app.core.exceptions import BM25IndexError
from app.retrieval.bm25_index import BM25Index, IndexedChunkEntry
from app.retrieval.tokenizer import BM25Tokenizer


def _make_entry(
    content: str,
    *,
    chunk_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    workspace_id: uuid.UUID | None = None,
    user_id: uuid.UUID | None = None,
    chunk_index: int = 0,
    source_file: str = "report.pdf",
) -> IndexedChunkEntry:
    return IndexedChunkEntry(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=document_id or uuid.uuid4(),
        workspace_id=workspace_id or uuid.uuid4(),
        user_id=user_id or uuid.uuid4(),
        chunk_index=chunk_index,
        content=content,
        source_file=source_file,
        page_number=1,
        sheet_name=None,
        row_start=None,
        row_end=None,
        section_heading="Section 1",
        chunk_type="text",
        token_count=len(content.split()),
    )


class TestBM25Tokenizer:
    """Verify consistent, Unicode-safe, technical-expression-preserving tokenization."""

    def setup_method(self) -> None:
        self.tokenizer = BM25Tokenizer()

    def test_preserves_technical_terms_and_case_consistency(self) -> None:
        doc_tokens = self.tokenizer.tokenize(
            "PICT uses C++, C#, Python, PostgreSQL, ChromaDB, and FastAPI."
        )
        assert "pict" in doc_tokens
        assert "c++" in doc_tokens
        assert "c#" in doc_tokens
        assert "python" in doc_tokens
        assert "postgresql" in doc_tokens
        assert "chromadb" in doc_tokens
        assert "fastapi" in doc_tokens
        assert self.tokenizer.tokenize("c++ C# FASTAPI") == ["c++", "c#", "fastapi"]

    def test_preserves_ids_dates_percentages_and_currency_figures(self) -> None:
        text = (
            "Invoice INV-2026-0045 for API-123 using gemini-embedding-001 on 2026-12-25: "
            "total ₹12,50,000 (12,50,000) with 98.75% accuracy."
        )
        tokens = self.tokenizer.tokenize(text)
        assert "inv-2026-0045" in tokens
        assert "api-123" in tokens
        assert "gemini-embedding-001" in tokens
        assert "2026-12-25" in tokens
        assert "₹1250000" in tokens
        assert "1250000" in tokens
        assert "98.75%" in tokens

        assert self.tokenizer.tokenize("INV-2026-0045") == ["inv-2026-0045"]
        assert self.tokenizer.tokenize("₹12,50,000") == ["₹1250000", "1250000"]
        assert self.tokenizer.tokenize("98.75%") == ["98.75%"]

    def test_unicode_and_empty_or_punctuation_inputs(self) -> None:
        assert self.tokenizer.tokenize("Résumé 東京 नमस्ते") == ["résumé", "東京", "नमस्ते"]
        assert self.tokenizer.tokenize("") == []
        assert self.tokenizer.tokenize("   \t\n  ") == []
        assert self.tokenizer.tokenize("!!! --- ... () []") == []


class TestBM25Index:
    """Verify Okapi BM25 scoring, ranking, tie-breaking, and edge cases."""

    def test_exact_terms_rare_terms_and_tf_ranking(self) -> None:
        c1 = _make_entry("General company overview and quarterly summary.")
        c2 = _make_entry("Invoice INV-2026-0045 total amount ₹12,50,000 approved.")
        c3 = _make_entry("C++ engine optimization with C++ memory pools and C++ SIMD.")
        c4 = _make_entry("C++ basic introduction.")

        index = BM25Index([c1, c2, c3, c4], k1=1.5, b=0.75)

        inv_hits = index.search("INV-2026-0045", top_k=5)
        assert len(inv_hits) == 1
        assert inv_hits[0].entry.chunk_id == c2.chunk_id
        assert inv_hits[0].score > 0.0

        fin_hits = index.search("₹12,50,000", top_k=5)
        assert len(fin_hits) == 1
        assert fin_hits[0].entry.chunk_id == c2.chunk_id

        cpp_hits = index.search("C++", top_k=5)
        assert [h.entry.chunk_id for h in cpp_hits] == [c3.chunk_id, c4.chunk_id]
        assert cpp_hits[0].score > cpp_hits[1].score

    def test_no_matches_empty_corpus_and_length_extremes(self) -> None:
        empty_index = BM25Index([])
        assert empty_index.search("python", top_k=5) == []

        short_chunk = _make_entry("FastAPI")
        long_chunk = _make_entry(
            "FastAPI " + " ".join(["boilerplate"] * 120)
        )
        index = BM25Index([long_chunk, short_chunk])

        assert index.search("nonexistent_term_xyz", top_k=5) == []
        hits = index.search("FastAPI", top_k=5)
        assert [h.entry.chunk_id for h in hits] == [short_chunk.chunk_id, long_chunk.chunk_id]

    def test_deterministic_tie_breaking_and_deduplication(self) -> None:
        id_a = uuid.UUID("00000000-0000-0000-0000-000000000001")
        id_b = uuid.UUID("00000000-0000-0000-0000-000000000002")
        e_b = _make_entry("ChromaDB vector database", chunk_id=id_b)
        e_a = _make_entry("ChromaDB vector database", chunk_id=id_a)
        e_dup = _make_entry("ChromaDB vector database", chunk_id=id_a)

        index = BM25Index([e_b, e_a, e_dup])
        assert index.corpus_size == 2

        hits = index.search("ChromaDB", top_k=5)
        assert [h.entry.chunk_id for h in hits] == [id_a, id_b]
        assert hits[0].score == hits[1].score

    def test_invalid_parameters_and_missing_content_raise(self) -> None:
        with pytest.raises(BM25IndexError):
            BM25Index([], k1=0.0)
        with pytest.raises(BM25IndexError):
            BM25Index([], b=1.5)
        with pytest.raises(BM25IndexError):
            BM25Index([_make_entry("   ")])
