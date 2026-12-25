"""Unit tests for Stage 7.1 query embedding, score conversion, and retrieval validation."""

import math
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingError,
    EmbeddingValidationError,
    VectorStoreError,
)
from app.embeddings import GeminiEmbeddingService
from app.retrieval import cosine_distance_to_similarity


def _settings(*, api_key: str | None = "fake-query-key", max_retries: int = 1) -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY=api_key,
        GEMINI_MAX_RETRIES=max_retries,
        GEMINI_EMBEDDING_RETRY_BASE_SECONDS=0.01,
    )


def _vec(dims: int = 768, val: float = 0.05) -> list[float]:
    return [val] * dims


class TestQueryEmbedding:
    def test_valid_query_uses_retrieval_query_task_and_768_dims(self) -> None:
        recorded: list[dict[str, object]] = []

        class _FakeModels:
            def embed_content(self, *, model: str, contents: str, config: object) -> object:
                recorded.append({"model": model, "contents": contents, "config": config})
                return SimpleNamespace(embeddings=[SimpleNamespace(values=_vec(768))])

        svc = GeminiEmbeddingService(
            _settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
        )
        vec = svc.embed_query("  What is Q1 revenue?  ")
        assert len(vec) == 768
        assert recorded[0]["model"] == "gemini-embedding-001"
        assert recorded[0]["contents"] == "What is Q1 revenue?"
        assert recorded[0]["config"].task_type == "RETRIEVAL_QUERY"  # type: ignore[union-attr]
        assert recorded[0]["config"].output_dimensionality == 768  # type: ignore[union-attr]

    def test_rejects_empty_and_invalid_query_embeddings(self) -> None:
        svc = GeminiEmbeddingService(_settings())
        with pytest.raises(EmbeddingValidationError, match="empty"):
            svc.embed_query("   ")

        class _BadDimModels:
            def embed_content(self, *, model: str, contents: str, config: object) -> object:
                return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])])

        bad_svc = GeminiEmbeddingService(
            _settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_BadDimModels()),
        )
        with pytest.raises(EmbeddingValidationError, match="dimensionality"):
            bad_svc.embed_query("hello")

        class _EmptyRespModels:
            def embed_content(self, *, model: str, contents: str, config: object) -> object:
                return SimpleNamespace(embeddings=[])

        empty_svc = GeminiEmbeddingService(
            _settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_EmptyRespModels()),
        )
        with pytest.raises(EmbeddingValidationError):
            empty_svc.embed_query("hello")

    def test_retries_transient_429_and_does_not_retry_401(self) -> None:
        calls = 0

        class _RateLimitErr(Exception):
            code = 429

        class _FlakyModels:
            def embed_content(self, *, model: str, contents: str, config: object) -> object:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise _RateLimitErr("rate limit")
                return SimpleNamespace(embeddings=[SimpleNamespace(values=_vec(768))])

        svc = GeminiEmbeddingService(
            _settings(max_retries=1),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FlakyModels()),
            sleep_fn=lambda _: None,
        )
        assert len(svc.embed_query("test")) == 768
        assert calls == 2

        auth_calls = 0

        class _AuthErr(Exception):
            code = 401

        class _UnauthorizedModels:
            def embed_content(self, *, model: str, contents: str, config: object) -> object:
                nonlocal auth_calls
                auth_calls += 1
                raise _AuthErr("bad key")

        bad_svc = GeminiEmbeddingService(
            _settings(max_retries=3),
            client_factory=lambda _k, _t: SimpleNamespace(models=_UnauthorizedModels()),
            sleep_fn=lambda _: None,
        )
        with pytest.raises(EmbeddingError):
            bad_svc.embed_query("test")
        assert auth_calls == 1

        missing_key_svc = GeminiEmbeddingService(_settings(api_key=None))
        with pytest.raises(EmbeddingConfigurationError):
            missing_key_svc.embed_query("test")


class TestDistanceAndSimilarityScores:
    def test_cosine_distance_conversion_and_bounds(self) -> None:
        assert cosine_distance_to_similarity(0.0) == 1.0
        assert cosine_distance_to_similarity(0.25) == 0.75
        assert cosine_distance_to_similarity(1.0) == 0.0
        assert cosine_distance_to_similarity(2.0) == -1.0

        with pytest.raises(VectorStoreError):
            cosine_distance_to_similarity(math.nan)
        with pytest.raises(VectorStoreError):
            cosine_distance_to_similarity(-0.5)
        with pytest.raises(VectorStoreError):
            cosine_distance_to_similarity(2.5)
