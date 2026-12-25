"""Phase 8 Stage 8.4 answer, citation, quote, and claim verification service."""

import uuid

from sqlalchemy.orm import Session

from app.generation.citations import CitationBuilder
from app.generation.schemas import (
    AnswerStatus,
    AnswerVerificationResult,
    CitationItem,
    ClaimVerificationItem,
    ClaimVerificationStatus,
    EvidenceItem,
    StructuredLLMAnswer,
)
from app.retrieval.tokenizer import BM25Tokenizer


class AnswerVerificationService:
    """Verifies citations, quotes, and claim-to-evidence grounding before returning answers."""

    def __init__(self, db: Session) -> None:
        self._citation_builder = CitationBuilder(db)
        self._tokenizer = BM25Tokenizer()

    def _claim_grounded_in_citations(
        self,
        *,
        claim_text: str,
        citations: list[CitationItem],
        supplied_evidence: dict[str, EvidenceItem],
    ) -> bool:
        """Deterministic lexical grounding check between claim and cited chunk content."""
        claim_tokens = {t for t in self._tokenizer.tokenize(claim_text) if len(t) >= 2}
        if not claim_tokens:
            return False

        cited_tokens: set[str] = set()
        for cit in citations:
            ev = supplied_evidence.get(cit.evidence_id)
            if ev is not None:
                cited_tokens.update(self._tokenizer.tokenize(ev.content))
            cited_tokens.update(self._tokenizer.tokenize(cit.supporting_quote))

        if not cited_tokens:
            return False

        overlap = claim_tokens & cited_tokens
        return len(overlap) >= 1

    def verify(
        self,
        *,
        user_id: uuid.UUID,
        workspace_id: uuid.UUID,
        structured_answer: StructuredLLMAnswer,
        supplied_evidence: list[EvidenceItem],
        allow_general_knowledge: bool,
    ) -> tuple[str, AnswerVerificationResult]:
        """Verify all claims and citations and produce a safe final answer + verification."""
        evidence_by_id = {item.evidence_id: item for item in supplied_evidence}
        warnings: list[str] = []
        all_valid_citations: list[CitationItem] = []
        invalid_evidence_ids: list[str] = []
        unsupported_claims: list[str] = []
        verified_claims: list[ClaimVerificationItem] = []
        citation_counter = 1

        if structured_answer.insufficient_evidence and not structured_answer.claims:
            return (
                structured_answer.answer.strip()
                or "The available documents do not provide sufficient information to answer.",
                AnswerVerificationResult(
                    overall_status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                    claims=[],
                    valid_citations=[],
                    invalid_evidence_ids=[],
                    unsupported_claims=[],
                    conflicting_evidence_detected=structured_answer.conflict_detected,
                    warnings=["Model reported insufficient evidence in retrieved context."],
                ),
            )

        for idx, draft in enumerate(structured_answer.claims, start=1):
            claim_id = f"CL{idx}"
            if draft.is_general_knowledge:
                if allow_general_knowledge:
                    verified_claims.append(
                        ClaimVerificationItem(
                            claim_id=claim_id,
                            claim_text=draft.claim_text,
                            evidence_ids=[],
                            citation_ids=[],
                            verification_status=ClaimVerificationStatus.SUPPORTED,
                            explanation="Explicitly marked general knowledge per configuration.",
                        )
                    )
                else:
                    unsupported_claims.append(draft.claim_text)
                    verified_claims.append(
                        ClaimVerificationItem(
                            claim_id=claim_id,
                            claim_text=draft.claim_text,
                            evidence_ids=[],
                            citation_ids=[],
                            verification_status=ClaimVerificationStatus.UNSUPPORTED,
                            explanation="General knowledge is disabled; no document citation.",
                        )
                    )
                continue

            if not draft.evidence_ids:
                unsupported_claims.append(draft.claim_text)
                verified_claims.append(
                    ClaimVerificationItem(
                        claim_id=claim_id,
                        claim_text=draft.claim_text,
                        evidence_ids=[],
                        citation_ids=[],
                        verification_status=ClaimVerificationStatus.UNSUPPORTED,
                        explanation="Claim lacked any evidence identifiers.",
                    )
                )
                continue

            cits, bad_ids, cit_warnings = self._citation_builder.build_for_evidence(
                user_id=user_id,
                workspace_id=workspace_id,
                supplied_evidence=evidence_by_id,
                requested_evidence_ids=draft.evidence_ids,
                proposed_quotes=draft.supporting_quotes,
                citation_counter_start=citation_counter,
            )
            citation_counter += len(cits)
            invalid_evidence_ids.extend(bad_ids)
            warnings.extend(cit_warnings)

            if not cits:
                unsupported_claims.append(draft.claim_text)
                verified_claims.append(
                    ClaimVerificationItem(
                        claim_id=claim_id,
                        claim_text=draft.claim_text,
                        evidence_ids=[],
                        citation_ids=[],
                        verification_status=ClaimVerificationStatus.UNSUPPORTED,
                        explanation="All referenced evidence IDs failed canonical verification.",
                    )
                )
                continue

            grounded = self._claim_grounded_in_citations(
                claim_text=draft.claim_text,
                citations=cits,
                supplied_evidence=evidence_by_id,
            )
            if not grounded:
                unsupported_claims.append(draft.claim_text)
                verified_claims.append(
                    ClaimVerificationItem(
                        claim_id=claim_id,
                        claim_text=draft.claim_text,
                        evidence_ids=[c.evidence_id for c in cits],
                        citation_ids=[],
                        verification_status=ClaimVerificationStatus.UNSUPPORTED,
                        explanation="Claim terms did not ground in the cited chunk content.",
                    )
                )
                continue

            all_valid_citations.extend(cits)
            status_val = (
                ClaimVerificationStatus.CONFLICTING
                if structured_answer.conflict_detected
                else (
                    ClaimVerificationStatus.PARTIALLY_SUPPORTED
                    if bad_ids
                    else ClaimVerificationStatus.SUPPORTED
                )
            )
            verified_claims.append(
                ClaimVerificationItem(
                    claim_id=claim_id,
                    claim_text=draft.claim_text,
                    evidence_ids=[c.evidence_id for c in cits],
                    citation_ids=[c.citation_id for c in cits],
                    verification_status=status_val,
                    explanation="Verified against canonical chunk metadata and content.",
                )
            )

        supported_count = sum(
            1
            for c in verified_claims
            if c.verification_status
            in {
                ClaimVerificationStatus.SUPPORTED,
                ClaimVerificationStatus.PARTIALLY_SUPPORTED,
                ClaimVerificationStatus.CONFLICTING,
            }
        )

        if structured_answer.conflict_detected and supported_count > 0:
            overall_status = AnswerStatus.CONFLICTING_EVIDENCE
        elif supported_count == 0 or (
            structured_answer.insufficient_evidence and not all_valid_citations
        ):
            overall_status = AnswerStatus.INSUFFICIENT_EVIDENCE
        elif unsupported_claims or structured_answer.insufficient_evidence:
            overall_status = AnswerStatus.PARTIALLY_SUPPORTED
        else:
            overall_status = AnswerStatus.SUPPORTED

        if overall_status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            final_answer = (
                "The available uploaded documents do not provide sufficient verified "
                "information to answer this question."
            )
            all_valid_citations = []
        elif unsupported_claims:
            # Strip unverified claims by surfacing only verified claims in the final answer
            supported_texts = [
                c.claim_text
                for c in verified_claims
                if c.verification_status != ClaimVerificationStatus.UNSUPPORTED
            ]
            final_answer = " ".join(supported_texts)
            if structured_answer.missing_information:
                final_answer += f" (Missing information: {structured_answer.missing_information})"
            warnings.append(
                f"Removed {len(unsupported_claims)} unsupported claim(s) during verification."
            )
        else:
            final_answer = structured_answer.answer.strip()
            if allow_general_knowledge and structured_answer.general_knowledge_note:
                final_answer += (
                    f"\n\nGeneral context (not from uploaded documents): "
                    f"{structured_answer.general_knowledge_note.strip()}"
                )

        return (
            final_answer,
            AnswerVerificationResult(
                overall_status=overall_status,
                claims=verified_claims,
                valid_citations=all_valid_citations,
                invalid_evidence_ids=invalid_evidence_ids,
                unsupported_claims=unsupported_claims,
                conflicting_evidence_detected=structured_answer.conflict_detected,
                warnings=warnings,
            ),
        )
