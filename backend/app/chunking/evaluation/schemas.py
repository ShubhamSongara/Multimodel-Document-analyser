"""Pydantic schemas for Phase 5 Stage 5.4 chunking evaluation and reporting."""

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from app.chunking.config import ChunkingConfig
from app.extraction.types import DocumentType


class EvaluationConfig(BaseModel):
    """Reproducible configuration for Stage 5.4 chunking evaluation."""

    model_config = ConfigDict(extra="forbid")

    size_configs: list[ChunkingConfig] = Field(
        default_factory=lambda: [
            ChunkingConfig(target_tokens=150, max_tokens=220, min_tokens=30, overlap_tokens=25),
            ChunkingConfig(target_tokens=350, max_tokens=500, min_tokens=50, overlap_tokens=50),
            ChunkingConfig(target_tokens=600, max_tokens=800, min_tokens=80, overlap_tokens=80),
        ]
    )
    overlap_configs: list[ChunkingConfig] = Field(
        default_factory=lambda: [
            ChunkingConfig(target_tokens=200, max_tokens=280, min_tokens=30, overlap_tokens=0),
            ChunkingConfig(target_tokens=200, max_tokens=280, min_tokens=30, overlap_tokens=30),
            ChunkingConfig(target_tokens=200, max_tokens=280, min_tokens=30, overlap_tokens=60),
        ]
    )
    top_k: int = Field(default=3, ge=1, le=20)
    excessive_overlap_ratio: float = Field(default=0.85, gt=0.0, le=1.0)


class DocumentSizeMetrics(BaseModel):
    """Evaluation metrics for a single small or large document."""

    model_config = ConfigDict(extra="forbid")

    document_label: str
    file_type: DocumentType
    size_category: str  # "small" or "large"
    chunk_count: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    min_tokens: int = Field(ge=0)
    max_tokens: int = Field(ge=0)
    avg_tokens: float = Field(ge=0.0)
    empty_chunk_count: int = Field(ge=0)
    oversized_chunk_count: int = Field(ge=0)
    content_preserved: bool
    errors: list[str] = Field(default_factory=list)


class OverlapMetrics(BaseModel):
    """Evaluation metrics for chunk overlap behavior."""

    model_config = ConfigDict(extra="forbid")

    config_label: str
    overlap_tokens_configured: int = Field(ge=0)
    adjacent_pair_count: int = Field(ge=0)
    pairs_with_shared_context: int = Field(ge=0)
    avg_shared_tokens: float = Field(ge=0.0)
    max_shared_ratio: float = Field(ge=0.0)
    duplicate_chunk_count: int = Field(ge=0)
    strategy_note: str


class SentenceIntegrityIssue(BaseModel):
    """Single detected sentence or boundary integrity issue."""

    model_config = ConfigDict(extra="forbid")

    chunk_index: int = Field(ge=0)
    issue_type: str
    severity: str  # "warning" or "error"
    detail: str


class SentenceIntegrityResult(BaseModel):
    """Summary of deterministic sentence-boundary checks."""

    model_config = ConfigDict(extra="forbid")

    total_chunks_checked: int = Field(ge=0)
    suspicious_boundary_count: int = Field(ge=0)
    corrupted_boundary_count: int = Field(ge=0)
    issues: list[SentenceIntegrityIssue] = Field(default_factory=list)


class TableReadabilityResult(BaseModel):
    """Deterministic table integrity and readability check result."""

    model_config = ConfigDict(extra="forbid")

    table_chunks_checked: int = Field(ge=0)
    headers_preserved: bool
    row_column_aligned: bool
    row_ranges_valid: bool
    empty_cells_intact: bool
    manual_review_required: bool = False
    issues: list[str] = Field(default_factory=list)


class MetadataValidationResult(BaseModel):
    """Validation summary across all 14 Stage 5.3 metadata fields."""

    model_config = ConfigDict(extra="forbid")

    chunks_checked: int = Field(ge=0)
    all_required_present: bool
    sequential_indexes_valid: bool
    token_counts_consistent: bool
    source_refs_valid: bool
    issues: list[str] = Field(default_factory=list)


class ChunkSizeComparisonRow(BaseModel):
    """Chunk-size distribution statistics for one ChunkingConfig."""

    model_config = ConfigDict(extra="forbid")

    config_label: str
    target_tokens: int
    max_tokens: int
    overlap_tokens: int
    total_chunks: int = Field(ge=0)
    avg_tokens: float = Field(ge=0.0)
    median_tokens: float = Field(ge=0.0)
    min_tokens: int = Field(ge=0)
    max_tokens_observed: int = Field(ge=0)
    undersized_chunks: int = Field(ge=0)
    oversized_chunks: int = Field(ge=0)


class RetrievalEvalCase(BaseModel):
    """Ground-truth evaluation question with expected relevant content and source."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    question: str
    category: str
    expected_substrings: list[str] = Field(min_length=1)
    expected_source_file: str | None = None
    expected_page_number: int | None = None
    expected_sheet_name: str | None = None
    expected_section_heading: str | None = None


class RetrievalCaseResult(BaseModel):
    """Per-question evaluation result from the lexical baseline."""

    model_config = ConfigDict(extra="forbid")

    question_id: str
    category: str
    relevant_found_at_k: bool
    recall_at_k: float = Field(ge=0.0, le=1.0)
    precision_at_k: float = Field(ge=0.0, le=1.0)
    source_ref_correct: bool
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class RetrievalUsefulnessSummary(BaseModel):
    """Aggregated evaluation-only lexical retrieval usefulness metrics."""

    model_config = ConfigDict(extra="forbid")

    config_label: str
    top_k: int = Field(ge=1)
    total_questions: int = Field(ge=0)
    retrieval_hit_rate: float = Field(ge=0.0, le=1.0)
    mean_recall_at_k: float = Field(ge=0.0, le=1.0)
    mean_precision_at_k: float = Field(ge=0.0, le=1.0)
    source_accuracy: float = Field(ge=0.0, le=1.0)
    case_results: list[RetrievalCaseResult] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class ChunkingEvaluationReport(BaseModel):
    """Complete, reproducible Stage 5.4 evaluation report."""

    model_config = ConfigDict(extra="forbid")

    evaluated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    formats_evaluated: list[DocumentType] = Field(default_factory=list)
    document_size_results: list[DocumentSizeMetrics] = Field(default_factory=list)
    overlap_results: list[OverlapMetrics] = Field(default_factory=list)
    sentence_integrity: SentenceIntegrityResult
    table_readability: TableReadabilityResult
    metadata_validation: MetadataValidationResult
    size_comparisons: list[ChunkSizeComparisonRow] = Field(default_factory=list)
    retrieval_comparisons: list[RetrievalUsefulnessSummary] = Field(default_factory=list)
    passed_checks: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)

    def to_markdown(self) -> str:
        """Render the structured evaluation report as reproducible Markdown."""
        lines = [
            "# Phase 5 — Stage 5.4: Chunking Evaluation Report",
            "",
            f"- **Evaluated at:** {self.evaluated_at}",
            f"- **Formats evaluated:** {', '.join(f.value for f in self.formats_evaluated)}",
            "",
            "## Document Size Evaluation",
            "| Label | Format | Size | Chunks | Avg Tokens | Empty | Oversized | Preserved |",
            "|---|---|---|---:|---:|---:|---:|---|",
        ]
        for row in self.document_size_results:
            lines.append(
                f"| {row.document_label} | {row.file_type.value} | {row.size_category} | "
                f"{row.chunk_count} | {row.avg_tokens:.1f} | {row.empty_chunk_count} | "
                f"{row.oversized_chunk_count} | {row.content_preserved} |"
            )

        lines.extend(
            [
                "",
                "## Overlap Evaluation",
                "| Config | Overlap | Pairs | Shared Pairs | Avg Shared | Duplicates |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for ov in self.overlap_results:
            lines.append(
                f"| {ov.config_label} | {ov.overlap_tokens_configured} | "
                f"{ov.adjacent_pair_count} | {ov.pairs_with_shared_context} | "
                f"{ov.avg_shared_tokens:.1f} | {ov.duplicate_chunk_count} |"
            )

        lines.extend(
            [
                "",
                "## Chunk-Size Comparison",
                "| Config | Target | Max | Overlap | Total | Avg | Median | Min | Max Obs |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sc in self.size_comparisons:
            lines.append(
                f"| {sc.config_label} | {sc.target_tokens} | {sc.max_tokens} | "
                f"{sc.overlap_tokens} | {sc.total_chunks} | {sc.avg_tokens:.1f} | "
                f"{sc.median_tokens:.1f} | {sc.min_tokens} | {sc.max_tokens_observed} |"
            )

        lines.extend(
            [
                "",
                "## Retrieval Usefulness (Lexical Baseline Only)",
                "| Config | Top-K | Questions | Hit Rate | Mean Recall@K | "
                "Mean Precision@K | Source Acc |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for rc in self.retrieval_comparisons:
            lines.append(
                f"| {rc.config_label} | {rc.top_k} | {rc.total_questions} | "
                f"{rc.retrieval_hit_rate:.2f} | {rc.mean_recall_at_k:.2f} | "
                f"{rc.mean_precision_at_k:.2f} | {rc.source_accuracy:.2f} |"
            )

        lines.extend(
            [
                "",
                "## Quality & Validation Summary",
                f"- **Sentence integrity:** "
                f"checked={self.sentence_integrity.total_chunks_checked}, "
                f"suspicious={self.sentence_integrity.suspicious_boundary_count}, "
                f"corrupted={self.sentence_integrity.corrupted_boundary_count}",
                f"- **Table readability:** checked={self.table_readability.table_chunks_checked}, "
                f"headers={self.table_readability.headers_preserved}, "
                f"aligned={self.table_readability.row_column_aligned}, "
                f"row_ranges={self.table_readability.row_ranges_valid}",
                f"- **Metadata validation:** checked={self.metadata_validation.chunks_checked}, "
                f"required={self.metadata_validation.all_required_present}, "
                f"sequential={self.metadata_validation.sequential_indexes_valid}, "
                f"tokens={self.metadata_validation.token_counts_consistent}, "
                f"source_refs={self.metadata_validation.source_refs_valid}",
                "",
                f"## Passed Checks ({len(self.passed_checks)})",
                *[f"- {item}" for item in self.passed_checks],
                "",
                f"## Failed Checks ({len(self.failed_checks)})",
                *([f"- {item}" for item in self.failed_checks] or ["- None"]),
                "",
                "## Recommendations",
                *[f"- {item}" for item in self.recommendations],
            ]
        )
        return "\n".join(lines)
