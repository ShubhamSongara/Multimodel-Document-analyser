"""Token budget and deterministic context preparation for Phase 8 generation."""

from dataclasses import dataclass

from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.core.exceptions import GenerationValidationError
from app.generation.schemas import EvidenceItem
from app.retrieval.schemas import HybridRetrievedChunkItem


@dataclass(frozen=True, slots=True)
class PreparedContext:
    """Result of deterministic context budget selection."""

    supplied_evidence: list[EvidenceItem]
    dropped_chunk_ids: list[str]
    estimated_input_tokens: int
    available_evidence_budget: int


class ContextBudgetManager:
    """Selects retrieved chunks deterministically within the model's context budget."""

    def __init__(self, token_counter: TokenCounter | None = None) -> None:
        self._counter = token_counter or EstimatedTokenCounter()

    def prepare(
        self,
        *,
        system_instruction: str,
        question: str,
        retrieved_items: list[HybridRetrievedChunkItem],
        max_context_tokens: int,
        reserved_output_tokens: int,
    ) -> PreparedContext:
        """Select highest-ranked chunks that fit within the token budget without truncation."""
        overhead_tokens = (
            self._counter.count_tokens(system_instruction)
            + self._counter.count_tokens(question)
            + 256
        )  # formatting wrapper & schema overhead
        available = max_context_tokens - reserved_output_tokens - overhead_tokens
        if available <= 0:
            raise GenerationValidationError(
                "Question and output reservation exceed the configured model context budget."
            )

        supplied: list[EvidenceItem] = []
        dropped: list[str] = []
        used_tokens = 0

        for idx, item in enumerate(retrieved_items, start=1):
            evidence_id = f"E{idx}"
            block_text = f"{item.source_file} {item.section_heading or ''} {item.content}"
            item_tokens = self._counter.count_tokens(block_text) + 32

            if used_tokens + item_tokens > available:
                dropped.append(str(item.chunk_id))
                continue

            used_tokens += item_tokens
            supplied.append(
                EvidenceItem(
                    evidence_id=evidence_id,
                    chunk_id=item.chunk_id,
                    document_id=item.document_id,
                    workspace_id=item.workspace_id,
                    content=item.content,
                    source_file=item.source_file,
                    page_number=item.page_number,
                    sheet_name=item.sheet_name,
                    row_start=item.row_start,
                    row_end=item.row_end,
                    section_heading=item.section_heading,
                    chunk_type=item.chunk_type,
                    token_count=item.token_count,
                    final_rank=item.final_rank,
                    dense_rank=item.dense_rank,
                    dense_similarity=item.dense_similarity,
                    bm25_rank=item.bm25_rank,
                    bm25_score=item.bm25_score,
                    rrf_score=item.rrf_score,
                    retrieval_sources=list(item.retrieval_sources),
                )
            )

        return PreparedContext(
            supplied_evidence=supplied,
            dropped_chunk_ids=dropped,
            estimated_input_tokens=overhead_tokens + used_tokens,
            available_evidence_budget=available,
        )
