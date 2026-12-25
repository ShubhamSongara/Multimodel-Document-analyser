"""Unit tests for Phase 8.1 GeminiGenerationService, context budget, and quotes."""

import uuid
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import (
    GenerationConfigurationError,
    GenerationError,
    GenerationRateLimitError,
    GenerationTimeoutError,
    GenerationValidationError,
)
from app.generation.citations import validate_or_extract_quote
from app.generation.context import ContextBudgetManager
from app.generation.llm_service import GeminiGenerationService
from app.generation.prompts import GROUNDED_SYSTEM_INSTRUCTION, build_grounded_user_prompt
from app.generation.schemas import EvidenceItem, LLMGenerationConfig
from app.retrieval.schemas import HybridRetrievedChunkItem


def _settings(**overrides) -> Settings:
    base = {
        "APP_NAME": "Test",
        "APP_ENV": "test",
        "DEBUG": False,
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/d",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "GEMINI_API_KEY": "fake-key",
        "GEMINI_GENERATION_MODEL": "gemini-2.5-flash",
        "GEMINI_GENERATION_MAX_RETRIES": 2,
        "GEMINI_GENERATION_RETRY_BASE_SECONDS": 0.01,
    }
    base.update(overrides)
    return Settings(**base)


class _RateLimitError(Exception):
    code = 429


class _Server503Error(Exception):
    code = 503


class TestGeminiGenerationService:
    """Verify GeminiGenerationService configuration, retries, and error mapping."""

    def test_valid_generation_and_usage(self) -> None:
        class _Models:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(
                    text='{"answer":"ok"}',
                    usage_metadata=SimpleNamespace(
                        prompt_token_count=42,
                        candidates_token_count=12,
                        total_token_count=54,
                    ),
                    candidates=[SimpleNamespace(finish_reason="STOP")],
                )

        svc = GeminiGenerationService(
            settings=_settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_Models()),
            sleep_fn=lambda _s: None,
        )
        res = svc.generate(
            system_instruction="You are grounded.",
            user_prompt="What is revenue?",
        )
        assert res.text == '{"answer":"ok"}'
        assert res.model == "gemini-2.5-flash"
        assert res.token_usage.total_tokens == 54
        assert res.finish_reason == "STOP"

    def test_rejects_embedding_model_missing_key_and_empty_prompts(self) -> None:
        svc_bad_model = GeminiGenerationService(
            settings=_settings(GEMINI_GENERATION_MODEL="gemini-embedding-001")
        )
        with pytest.raises(GenerationConfigurationError):
            svc_bad_model.default_config()

        svc_no_key = GeminiGenerationService(settings=_settings(GEMINI_API_KEY=""))
        with pytest.raises(GenerationConfigurationError):
            svc_no_key.generate(
                system_instruction="sys",
                user_prompt="user",
                config=LLMGenerationConfig(model_name="gemini-2.5-flash"),
            )

        svc = GeminiGenerationService(settings=_settings())
        with pytest.raises(GenerationValidationError):
            svc.generate(system_instruction="sys", user_prompt="   ")
        with pytest.raises(GenerationValidationError):
            svc.generate(system_instruction="   ", user_prompt="user")

    def test_retries_transient_error_then_succeeds(self) -> None:
        calls = {"n": 0}

        class _Models:
            def generate_content(self, **_kwargs):
                calls["n"] += 1
                if calls["n"] < 2:
                    raise _Server503Error("transient 503")
                return SimpleNamespace(text="recovered", usage_metadata=None, candidates=[])

        svc = GeminiGenerationService(
            settings=_settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_Models()),
            sleep_fn=lambda _s: None,
        )
        res = svc.generate(system_instruction="sys", user_prompt="prompt")
        assert res.text == "recovered"
        assert calls["n"] == 2

    def test_rate_limit_timeout_and_empty_response(self) -> None:
        class _RateModels:
            def generate_content(self, **_kwargs):
                raise _RateLimitError("429 quota")

        svc_429 = GeminiGenerationService(
            settings=_settings(GEMINI_GENERATION_MAX_RETRIES=1),
            client_factory=lambda _k, _t: SimpleNamespace(models=_RateModels()),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(GenerationRateLimitError):
            svc_429.generate(system_instruction="sys", user_prompt="prompt")

        class _TimeoutModels:
            def generate_content(self, **_kwargs):
                raise TimeoutError("timed out")

        svc_to = GeminiGenerationService(
            settings=_settings(GEMINI_GENERATION_MAX_RETRIES=0),
            client_factory=lambda _k, _t: SimpleNamespace(models=_TimeoutModels()),
            sleep_fn=lambda _s: None,
        )
        with pytest.raises(GenerationTimeoutError):
            svc_to.generate(system_instruction="sys", user_prompt="prompt")

        class _EmptyModels:
            def generate_content(self, **_kwargs):
                return SimpleNamespace(text="   ", usage_metadata=None, candidates=[])

        svc_empty = GeminiGenerationService(
            settings=_settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_EmptyModels()),
        )
        with pytest.raises(GenerationError):
            svc_empty.generate(system_instruction="sys", user_prompt="prompt")


class TestContextAndQuotes:
    """Verify ContextBudgetManager, prompt construction, and quote validation."""

    def test_context_budget_drops_overflow_chunks_without_splitting(self) -> None:
        mgr = ContextBudgetManager()
        ws_id = uuid.uuid4()
        doc_id = uuid.uuid4()
        items = [
            HybridRetrievedChunkItem(
                final_rank=i,
                chunk_id=uuid.uuid4(),
                document_id=doc_id,
                workspace_id=ws_id,
                content="word " * 120,
                source_file="doc.pdf",
                page_number=i,
                chunk_type="pdf_page",
                token_count=120,
                rrf_score=0.03,
                retrieval_sources=["dense"],
            )
            for i in range(1, 5)
        ]
        prepared = mgr.prepare(
            system_instruction=GROUNDED_SYSTEM_INSTRUCTION,
            question="Summarize revenue.",
            retrieved_items=items,
            max_context_tokens=1100,
            reserved_output_tokens=200,
        )
        assert len(prepared.supplied_evidence) >= 1
        assert len(prepared.dropped_chunk_ids) >= 1

        prompt = build_grounded_user_prompt(
            question="Summarize revenue.",
            evidence_items=prepared.supplied_evidence,
            allow_general_knowledge=False,
        )
        assert '<evidence id="E1"' in prompt
        assert "General knowledge is NOT permitted" in prompt

    def test_quote_validation_never_returns_fabricated_quote(self) -> None:
        canonical = "Invoice INV-2026-0045 total amount is ₹12,50,000."
        q1, ex1 = validate_or_extract_quote(
            proposed_quote="Invoice INV-2026-0045",
            canonical_content=canonical,
        )
        assert q1 == "Invoice INV-2026-0045"
        assert ex1 is False

        # Fabricated quote falls back to exact canonical excerpt
        q2, ex2 = validate_or_extract_quote(
            proposed_quote="Completely fabricated revenue of $999M",
            canonical_content=canonical,
        )
        assert q2 == canonical
        assert ex2 is True
        assert isinstance(EvidenceItem.__name__, str)
