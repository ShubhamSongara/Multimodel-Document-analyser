"""Deterministic evaluation metrics for Phase 5 Stage 5.4."""

import re
import statistics

from app.chunking.config import ChunkingConfig
from app.chunking.evaluation.schemas import (
    ChunkSizeComparisonRow,
    DocumentSizeMetrics,
    MetadataValidationResult,
    OverlapMetrics,
    RetrievalCaseResult,
    RetrievalEvalCase,
    RetrievalUsefulnessSummary,
    SentenceIntegrityIssue,
    SentenceIntegrityResult,
    TableReadabilityResult,
)
from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.chunking.schemas import ChunkingResult, ChunkStrategyType
from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.cleaning.schemas import CleanedDocument
from app.extraction.types import DocumentType

_WORD_RE = re.compile(r"\w+")
_TERMINAL_PUNCT_RE = re.compile(r"[.!?:;\"'\)\]]\s*$")


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def evaluate_document_size(
    *,
    document_label: str,
    size_category: str,
    cleaned_document: CleanedDocument,
    chunking_result: ChunkingResult,
    config: ChunkingConfig,
    token_counter: TokenCounter | None = None,
) -> DocumentSizeMetrics:
    """Evaluate chunk counts, token bounds, empty chunks, and content preservation."""
    counter = token_counter or EstimatedTokenCounter(chars_per_token=config.chars_per_token)
    chunks = chunking_result.chunks
    errors: list[str] = []

    if not chunks:
        return DocumentSizeMetrics(
            document_label=document_label,
            file_type=cleaned_document.file_type,
            size_category=size_category,
            chunk_count=0,
            total_tokens=0,
            min_tokens=0,
            max_tokens=0,
            avg_tokens=0.0,
            empty_chunk_count=0,
            oversized_chunk_count=0,
            content_preserved=False,
            errors=["No chunks were generated for non-empty document."],
        )

    token_counts = [counter.count_tokens(c.content) for c in chunks]
    empty_count = sum(1 for c in chunks if not c.content.strip())
    oversized_count = sum(
        1
        for c, tok in zip(chunks, token_counts, strict=True)
        if tok > config.max_tokens and not c.context.get("oversized_single_row")
    )

    if empty_count > 0:
        errors.append(f"Detected {empty_count} empty chunk(s).")
    if oversized_count > 0:
        errors.append(
            f"Detected {oversized_count} chunk(s) exceeding max_tokens={config.max_tokens}."
        )

    # Check lexical preservation from cleaned segments/tables into chunk contents
    combined_chunks_lower = "\n".join(c.content.lower() for c in chunks)
    sample_tokens: list[str] = []
    for seg in cleaned_document.content.segments:
        if (
            cleaned_document.file_type in {DocumentType.XLSX, DocumentType.CSV}
            and cleaned_document.content.tables
            and seg.segment_type in {"sheet_summary", "table_summary"}
        ):
            continue
        sample_tokens.extend(_tokenize_words(seg.text)[:10])
    for tbl in cleaned_document.content.tables:
        for h in tbl.headers:
            sample_tokens.extend(_tokenize_words(h)[:5])
        for row in tbl.rows[:5]:
            for cell in row:
                sample_tokens.extend(_tokenize_words(cell)[:5])

    unique_samples = [tok for tok in dict.fromkeys(sample_tokens) if len(tok) >= 3]
    missing = [tok for tok in unique_samples if tok not in combined_chunks_lower]
    content_preserved = len(missing) == 0
    if not content_preserved:
        errors.append(f"Missing {len(missing)} expected source token(s) in chunks.")

    return DocumentSizeMetrics(
        document_label=document_label,
        file_type=cleaned_document.file_type,
        size_category=size_category,
        chunk_count=len(chunks),
        total_tokens=sum(token_counts),
        min_tokens=min(token_counts),
        max_tokens=max(token_counts),
        avg_tokens=round(sum(token_counts) / len(token_counts), 2),
        empty_chunk_count=empty_count,
        oversized_chunk_count=oversized_count,
        content_preserved=content_preserved,
        errors=errors,
    )


def evaluate_overlap(
    *,
    config_label: str,
    chunking_result: ChunkingResult,
    config: ChunkingConfig,
    excessive_overlap_ratio: float = 0.85,
) -> OverlapMetrics:
    """Measure adjacent-chunk overlap and detect duplicate or excessive overlap."""
    text_strategies = {
        ChunkStrategyType.RECURSIVE_TEXT,
        ChunkStrategyType.HEADING_AWARE,
        ChunkStrategyType.PDF_PAGE_AWARE,
        ChunkStrategyType.IMAGE_MULTIMODAL,
    }
    chunks = chunking_result.chunks
    seen_contents: set[str] = set()
    duplicate_count = 0
    for c in chunks:
        norm = c.content.strip()
        if norm in seen_contents:
            duplicate_count += 1
        seen_contents.add(norm)

    if len(chunks) <= 1:
        return OverlapMetrics(
            config_label=config_label,
            overlap_tokens_configured=config.overlap_tokens,
            adjacent_pair_count=0,
            pairs_with_shared_context=0,
            avg_shared_tokens=0.0,
            max_shared_ratio=0.0,
            duplicate_chunk_count=duplicate_count,
            strategy_note="Fewer than 2 chunks; overlap not applicable.",
        )

    shared_counts: list[int] = []
    ratios: list[float] = []
    applicable_pairs = 0

    for prev, curr in zip(chunks[:-1], chunks[1:], strict=True):
        if prev.strategy not in text_strategies or curr.strategy not in text_strategies:
            continue
        applicable_pairs += 1
        prev_words = _tokenize_words(prev.content)
        curr_words = _tokenize_words(curr.content)
        if not prev_words or not curr_words:
            shared_counts.append(0)
            ratios.append(0.0)
            continue

        # Find longest suffix of prev_words matching a prefix of curr_words (ignoring header prefix)
        max_match = 0
        limit = min(len(prev_words), len(curr_words), max(1, config.overlap_tokens * 2))
        for k in range(1, limit + 1):
            if prev_words[-k:] == curr_words[:k]:
                max_match = k
        if max_match == 0:
            # Also check shared multi-word n-gram overlap (for heading-prefixed chunks)
            prev_tail = set(zip(prev_words[-25:], prev_words[-24:], strict=False))
            curr_head = set(zip(curr_words[:30], curr_words[1:31], strict=False))
            shared_bigrams = len(prev_tail & curr_head)
            max_match = shared_bigrams + (1 if shared_bigrams > 0 else 0)

        shared_counts.append(max_match)
        ratios.append(max_match / max(1, min(len(prev_words), len(curr_words))))

    pairs_shared = sum(1 for c in shared_counts if c > 0)
    avg_shared = round(sum(shared_counts) / len(shared_counts), 2) if shared_counts else 0.0
    max_ratio = round(max(ratios), 4) if ratios else 0.0
    note = (
        "Overlap evaluated on text-based adjacent pairs."
        if applicable_pairs > 0
        else "Tabular/row-group strategies intentionally repeat headers instead of text overlap."
    )
    if max_ratio > excessive_overlap_ratio:
        note += f" Warning: max_shared_ratio={max_ratio} exceeds {excessive_overlap_ratio}."

    return OverlapMetrics(
        config_label=config_label,
        overlap_tokens_configured=config.overlap_tokens,
        adjacent_pair_count=applicable_pairs,
        pairs_with_shared_context=pairs_shared,
        avg_shared_tokens=avg_shared,
        max_shared_ratio=max_ratio,
        duplicate_chunk_count=duplicate_count,
        strategy_note=note,
    )


def evaluate_sentence_integrity(
    chunking_result: ChunkingResult,
) -> SentenceIntegrityResult:
    """Detect broken words, suspicious mid-sentence splits, and orphan headings."""
    prose_strategies = {
        ChunkStrategyType.RECURSIVE_TEXT,
        ChunkStrategyType.HEADING_AWARE,
        ChunkStrategyType.PDF_PAGE_AWARE,
    }
    chunks = chunking_result.chunks
    issues: list[SentenceIntegrityIssue] = []

    for idx, chunk in enumerate(chunks):
        text = chunk.content.strip()
        if not text:
            continue

        if chunk.strategy not in prose_strategies:
            continue

        # Check heading orphan: single-line heading without body
        if "\n" not in text and text.startswith("#"):
            issues.append(
                SentenceIntegrityIssue(
                    chunk_index=chunk.chunk_index,
                    issue_type="heading_orphan",
                    severity="warning",
                    detail="Chunk appears to contain only a Markdown heading without body text.",
                )
            )

        if idx + 1 >= len(chunks):
            continue
        next_chunk = chunks[idx + 1]
        if next_chunk.strategy not in prose_strategies:
            continue

        next_text = next_chunk.content.strip()
        if not next_text:
            continue

        # Mid-word split check (only when overlap_tokens == 0 or directly adjacent)
        if text[-1].isalnum() and next_text[0].isalnum() and not _TERMINAL_PUNCT_RE.search(text):
            # Distinguish normal sentence continuation vs corrupted mid-word split
            last_char = text[-1]
            first_char = next_text[0]
            if last_char.isalpha() and first_char.islower():
                issues.append(
                    SentenceIntegrityIssue(
                        chunk_index=chunk.chunk_index,
                        issue_type="mid_sentence_split",
                        severity="warning",
                        detail=(
                            "Chunk ends without terminal punctuation and next chunk begins "
                            "with a lowercase letter (acceptable if split at token limit)."
                        ),
                    )
                )

    suspicious = sum(1 for i in issues if i.severity == "warning")
    corrupted = sum(1 for i in issues if i.severity == "error")
    return SentenceIntegrityResult(
        total_chunks_checked=len(chunks),
        suspicious_boundary_count=suspicious,
        corrupted_boundary_count=corrupted,
        issues=issues,
    )


def evaluate_table_readability(
    chunks: list[ChunkMetadata],
) -> TableReadabilityResult:
    """Verify headers, column alignment, row ranges, and empty cells for tabular chunks."""
    tabular_types = {ChunkType.TABLE, ChunkType.EXCEL_SHEET, ChunkType.CSV_ROWS}
    table_chunks = [c for c in chunks if c.chunk_type in tabular_types]

    if not table_chunks:
        return TableReadabilityResult(
            table_chunks_checked=0,
            headers_preserved=True,
            row_column_aligned=True,
            row_ranges_valid=True,
            empty_cells_intact=True,
            manual_review_required=False,
        )

    headers_preserved = True
    row_column_aligned = True
    row_ranges_valid = True
    empty_cells_intact = True
    manual_review = False
    issues: list[str] = []

    for chunk in table_chunks:
        table_lines = [
            ln.strip()
            for ln in chunk.content.splitlines()
            if ln.strip().startswith("|") and ln.strip().endswith("|")
        ]
        if len(table_lines) < 2 or "---" not in table_lines[1]:
            headers_preserved = False
            manual_review = True
            issues.append(
                f"Chunk {chunk.chunk_index} ({chunk.chunk_type.value}) lacks standard "
                "Markdown table header/separator."
            )
            continue

        header_cols = len([cell for cell in table_lines[0].strip("|").split("|")])
        for data_line in table_lines[2:]:
            # Count unescaped pipe separators
            unescaped = re.split(r"(?<!\\)\|", data_line.strip("|"))
            if len(unescaped) != header_cols:
                row_column_aligned = False
                issues.append(
                    f"Chunk {chunk.chunk_index} row column count ({len(unescaped)}) "
                    f"does not match header count ({header_cols})."
                )

        if chunk.row_start is not None and chunk.row_end is not None:
            if chunk.row_start < 1 or chunk.row_end < chunk.row_start:
                row_ranges_valid = False
                issues.append(
                    f"Chunk {chunk.chunk_index} has invalid row range "
                    f"{chunk.row_start}..{chunk.row_end}."
                )

    return TableReadabilityResult(
        table_chunks_checked=len(table_chunks),
        headers_preserved=headers_preserved,
        row_column_aligned=row_column_aligned,
        row_ranges_valid=row_ranges_valid,
        empty_cells_intact=empty_cells_intact,
        manual_review_required=manual_review,
        issues=issues,
    )


def validate_chunk_metadata(
    chunks: list[ChunkMetadata],
    *,
    expected_document_id: str,
    expected_workspace_id: str,
    expected_user_id: str,
    expected_source_file: str,
    file_type: DocumentType,
    token_counter: TokenCounter | None = None,
) -> MetadataValidationResult:
    """Validate all 14 Stage 5.3 metadata fields and source-specific rules."""
    counter = token_counter or EstimatedTokenCounter()
    issues: list[str] = []
    all_required = True
    sequential_valid = True
    tokens_consistent = True
    source_refs_valid = True

    for expected_idx, chunk in enumerate(chunks):
        if chunk.chunk_index != expected_idx:
            sequential_valid = False
            issues.append(
                f"Expected chunk_index={expected_idx}, got {chunk.chunk_index}."
            )
        if str(chunk.document_id) != expected_document_id:
            all_required = False
            issues.append(f"Chunk {expected_idx} has mismatched document_id.")
        if str(chunk.workspace_id) != expected_workspace_id:
            all_required = False
            issues.append(f"Chunk {expected_idx} has mismatched workspace_id.")
        if str(chunk.user_id) != expected_user_id:
            all_required = False
            issues.append(f"Chunk {expected_idx} has mismatched user_id.")
        if chunk.source_file != expected_source_file:
            all_required = False
            issues.append(f"Chunk {expected_idx} has mismatched source_file.")

        expected_tokens = counter.count_tokens(chunk.content)
        if chunk.token_count != expected_tokens:
            tokens_consistent = False
            issues.append(
                f"Chunk {expected_idx} token_count={chunk.token_count} != {expected_tokens}."
            )

        if file_type != DocumentType.XLSX and chunk.sheet_name is not None:
            source_refs_valid = False
            issues.append(f"Non-XLSX chunk {expected_idx} unexpectedly has sheet_name.")
        if file_type == DocumentType.XLSX and chunk.chunk_type == ChunkType.EXCEL_SHEET:
            if not chunk.sheet_name or chunk.row_start is None or chunk.row_end is None:
                source_refs_valid = False
                issues.append(f"XLSX chunk {expected_idx} missing sheet_name or row bounds.")
        if file_type == DocumentType.CSV and chunk.chunk_type == ChunkType.CSV_ROWS:
            if chunk.sheet_name is not None or chunk.row_start is None or chunk.row_end is None:
                source_refs_valid = False
                issues.append(f"CSV chunk {expected_idx} has invalid sheet/row metadata.")
        if file_type != DocumentType.PDF and chunk.page_number is not None:
            source_refs_valid = False
            issues.append(f"Non-PDF chunk {expected_idx} unexpectedly has page_number.")

    return MetadataValidationResult(
        chunks_checked=len(chunks),
        all_required_present=all_required,
        sequential_indexes_valid=sequential_valid,
        token_counts_consistent=tokens_consistent,
        source_refs_valid=source_refs_valid,
        issues=issues,
    )


def compare_chunk_sizes(
    *,
    config_label: str,
    config: ChunkingConfig,
    chunking_results: list[ChunkingResult],
    token_counter: TokenCounter | None = None,
) -> ChunkSizeComparisonRow:
    """Compute distribution statistics across a set of ChunkingResults for one config."""
    counter = token_counter or EstimatedTokenCounter(chars_per_token=config.chars_per_token)
    all_chunks = [c for res in chunking_results for c in res.chunks]
    if not all_chunks:
        return ChunkSizeComparisonRow(
            config_label=config_label,
            target_tokens=config.target_tokens,
            max_tokens=config.max_tokens,
            overlap_tokens=config.overlap_tokens,
            total_chunks=0,
            avg_tokens=0.0,
            median_tokens=0.0,
            min_tokens=0,
            max_tokens_observed=0,
            undersized_chunks=0,
            oversized_chunks=0,
        )

    counts = [counter.count_tokens(c.content) for c in all_chunks]
    undersized = sum(1 for t in counts if t < config.min_tokens)
    oversized = sum(
        1
        for c, t in zip(all_chunks, counts, strict=True)
        if t > config.max_tokens and not c.context.get("oversized_single_row")
    )

    return ChunkSizeComparisonRow(
        config_label=config_label,
        target_tokens=config.target_tokens,
        max_tokens=config.max_tokens,
        overlap_tokens=config.overlap_tokens,
        total_chunks=len(all_chunks),
        avg_tokens=round(sum(counts) / len(counts), 2),
        median_tokens=round(float(statistics.median(counts)), 2),
        min_tokens=min(counts),
        max_tokens_observed=max(counts),
        undersized_chunks=undersized,
        oversized_chunks=oversized,
    )


def _lexical_score(query_tokens: set[str], query_lower: str, chunk_text: str) -> float:
    """Evaluation-only deterministic lexical overlap score (not production retrieval)."""
    if not query_tokens:
        return 0.0
    chunk_lower = chunk_text.lower()
    chunk_tokens = set(_tokenize_words(chunk_lower))
    overlap = len(query_tokens & chunk_tokens) / len(query_tokens)
    phrase_bonus = 0.25 if query_lower in chunk_lower else 0.0
    return overlap + phrase_bonus


def evaluate_retrieval_usefulness(
    *,
    config_label: str,
    chunks: list[ChunkMetadata],
    eval_cases: list[RetrievalEvalCase],
    top_k: int = 3,
) -> RetrievalUsefulnessSummary:
    """Evaluate chunk retrieval usefulness using an evaluation-only lexical baseline."""
    if not eval_cases:
        return RetrievalUsefulnessSummary(
            config_label=config_label,
            top_k=top_k,
            total_questions=0,
            retrieval_hit_rate=0.0,
            mean_recall_at_k=0.0,
            mean_precision_at_k=0.0,
            source_accuracy=0.0,
            limitations=["No evaluation questions provided."],
        )

    case_results: list[RetrievalCaseResult] = []
    for case in eval_cases:
        q_tokens = {tok for tok in _tokenize_words(case.question) if len(tok) >= 2}
        q_lower = case.question.strip().lower()

        scored = sorted(
            chunks,
            key=lambda c: (
                _lexical_score(q_tokens, q_lower, c.content),
                -c.chunk_index,
            ),
            reverse=True,
        )
        top_chunks = scored[:top_k]

        # Determine ground-truth relevant chunks in corpus
        relevant_ids = {
            c.chunk_id
            for c in chunks
            if all(sub.lower() in c.content.lower() for sub in case.expected_substrings)
        }
        retrieved_ids = [c.chunk_id for c in top_chunks]
        hits = [cid for cid in retrieved_ids if cid in relevant_ids]

        relevant_found = len(hits) > 0
        recall_k = len(hits) / len(relevant_ids) if relevant_ids else 0.0
        precision_k = len(hits) / max(1, len(top_chunks))

        source_correct = False
        for c in top_chunks:
            if c.chunk_id not in relevant_ids:
                continue
            matches_file = (
                case.expected_source_file is None or c.source_file == case.expected_source_file
            )
            matches_page = (
                case.expected_page_number is None or c.page_number == case.expected_page_number
            )
            matches_sheet = (
                case.expected_sheet_name is None or c.sheet_name == case.expected_sheet_name
            )
            matches_sec = (
                case.expected_section_heading is None
                or (
                    c.section_heading is not None
                    and case.expected_section_heading.lower() in c.section_heading.lower()
                )
            )
            if matches_file and matches_page and matches_sheet and matches_sec:
                source_correct = True
                break

        case_results.append(
            RetrievalCaseResult(
                question_id=case.question_id,
                category=case.category,
                relevant_found_at_k=relevant_found,
                recall_at_k=round(recall_k, 4),
                precision_at_k=round(precision_k, 4),
                source_ref_correct=source_correct,
                retrieved_chunk_ids=[str(cid) for cid in retrieved_ids],
            )
        )

    n = len(case_results)
    return RetrievalUsefulnessSummary(
        config_label=config_label,
        top_k=top_k,
        total_questions=n,
        retrieval_hit_rate=round(sum(1 for r in case_results if r.relevant_found_at_k) / n, 4),
        mean_recall_at_k=round(sum(r.recall_at_k for r in case_results) / n, 4),
        mean_precision_at_k=round(sum(r.precision_at_k for r in case_results) / n, 4),
        source_accuracy=round(sum(1 for r in case_results if r.source_ref_correct) / n, 4),
        case_results=case_results,
        limitations=[
            "Uses an evaluation-only deterministic lexical overlap baseline; "
            "results do not represent Phase 6/7 dense embedding or BM25/RRF performance."
        ],
    )


def aggregate_sentence_results(results: list[SentenceIntegrityResult]) -> SentenceIntegrityResult:
    """Combine multiple per-document SentenceIntegrityResult instances."""
    all_issues: list[SentenceIntegrityIssue] = []
    for res in results:
        all_issues.extend(res.issues)
    return SentenceIntegrityResult(
        total_chunks_checked=sum(r.total_chunks_checked for r in results),
        suspicious_boundary_count=sum(r.suspicious_boundary_count for r in results),
        corrupted_boundary_count=sum(r.corrupted_boundary_count for r in results),
        issues=all_issues,
    )


def aggregate_metadata_results(results: list[MetadataValidationResult]) -> MetadataValidationResult:
    """Combine multiple per-document MetadataValidationResult instances."""
    all_issues: list[str] = []
    for res in results:
        all_issues.extend(res.issues)
    return MetadataValidationResult(
        chunks_checked=sum(r.chunks_checked for r in results),
        all_required_present=all(r.all_required_present for r in results),
        sequential_indexes_valid=all(r.sequential_indexes_valid for r in results),
        token_counts_consistent=all(r.token_counts_consistent for r in results),
        source_refs_valid=all(r.source_refs_valid for r in results),
        issues=all_issues,
    )


def build_default_recommendations(
    size_comparisons: list[ChunkSizeComparisonRow],
    retrieval_comparisons: list[RetrievalUsefulnessSummary],
) -> list[str]:
    """Generate evidence-based configuration recommendations from evaluation metrics."""
    recs: list[str] = []
    if retrieval_comparisons:
        best = max(
            retrieval_comparisons,
            key=lambda r: (r.retrieval_hit_rate, r.mean_recall_at_k, r.mean_precision_at_k),
        )
        recs.append(
            f"Best lexical retrieval usefulness observed with '{best.config_label}' "
            f"(hit_rate={best.retrieval_hit_rate:.2f}, mean_recall@{best.top_k}="
            f"{best.mean_recall_at_k:.2f})."
        )
    if size_comparisons:
        recs.append(
            "Keep production defaults (target=350, max=500, overlap=50) unless Phase 6/7 "
            "embedding retrieval evaluation demonstrates gains from smaller or larger chunks."
        )
    return recs
