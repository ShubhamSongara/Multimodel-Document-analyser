"""Unit tests for Phase 6.1 GeminiEmbeddingService (mocked SDK responses)."""

import math
import uuid
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.chunking.metadata_schemas import ChunkMetadata, ChunkType
from app.core.config import Settings
from app.core.exceptions import EmbeddingConfigurationError, EmbeddingValidationError
from app.embeddings import (
    EmbeddingConfig,
    EmbeddingStatus,
    GeminiEmbeddingService,
    validate_embedding_vector,
)


def _settings(*, api_key: str | None = "fake-test-key", max_retries: int = 2) -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY=api_key,
        GEMINI_MAX_RETRIES=max_retries,
        GEMINI_EMBEDDING_RETRY_BASE_SECONDS=0.01,
    )


def _make_chunk(
    idx: int = 0,
    content: str = "Sample chunk text.",
    *,
    token_count: int = 4,
    doc_id: uuid.UUID | None = None,
) -> ChunkMetadata:
    return ChunkMetadata(
        chunk_id=uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        workspace_id=uuid.uuid4(),
        user_id=uuid.uuid4(),
        chunk_index=idx,
        content=content,
        source_file="doc.pdf",
        chunk_type=ChunkType.PDF_PAGE,
        token_count=token_count,
    )


def _fake_vec(dims: int = 768, seed: float = 0.1) -> list[float]:
    return [seed + (i * 0.0001) for i in range(dims)]


class TestEmbeddingConfiguration:
    def test_loads_defaults_from_settings_and_rejects_invalid_config(self) -> None:
        cfg = EmbeddingConfig.from_settings(_settings())
        assert cfg.model_name == "gemini-embedding-001"
        assert cfg.dimensions == 768
        assert cfg.task_type == "RETRIEVAL_DOCUMENT"
        assert cfg.max_input_tokens == 2048

        with pytest.raises(ValidationError):
            EmbeddingConfig(task_type="INVALID_TASK")
        with pytest.raises(ValidationError):
            EmbeddingConfig(dimensions=0)
        with pytest.raises(ValidationError):
            EmbeddingConfig(model_name="   ")

    def test_missing_api_key_raises_configuration_error(self) -> None:
        service = GeminiEmbeddingService(_settings(api_key=None))
        with pytest.raises(EmbeddingConfigurationError, match="GEMINI_API_KEY"):
            service.embed_chunks([_make_chunk()])


class TestVectorValidation:
    def test_accepts_valid_and_rejects_invalid_vectors(self) -> None:
        valid = validate_embedding_vector([0.1, 0.2, 0.3], expected_dimensions=3)
        assert valid == [0.1, 0.2, 0.3]

        with pytest.raises(EmbeddingValidationError, match="missing"):
            validate_embedding_vector(None, expected_dimensions=3)
        with pytest.raises(EmbeddingValidationError, match="empty"):
            validate_embedding_vector([], expected_dimensions=3)
        with pytest.raises(EmbeddingValidationError, match="dimensionality"):
            validate_embedding_vector([0.1, 0.2], expected_dimensions=3)
        with pytest.raises(EmbeddingValidationError, match="non-finite"):
            validate_embedding_vector([0.1, math.nan, 0.3], expected_dimensions=3)
        with pytest.raises(EmbeddingValidationError, match="non-finite"):
            validate_embedding_vector([0.1, math.inf, 0.3], expected_dimensions=3)


class TestEmbeddingServiceAndBatching:
    def test_embeds_multiple_chunks_with_exact_mapping_and_empty_input(self) -> None:
        recorded_calls: list[dict[str, object]] = []

        class _FakeModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                recorded_calls.append({"model": model, "contents": contents, "config": config})
                return SimpleNamespace(
                    embeddings=[
                        SimpleNamespace(values=_fake_vec(768, 0.1 * (i + 1)))
                        for i in range(len(contents))
                    ]
                )

        svc = GeminiEmbeddingService(
            _settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
        )
        assert svc.embed_chunks([]).total_chunks == 0

        doc_id = uuid.uuid4()
        chunks = [_make_chunk(0, "First", doc_id=doc_id), _make_chunk(1, "Second", doc_id=doc_id)]
        res = svc.embed_chunks(chunks)

        assert res.total_chunks == 2
        assert res.succeeded_count == 2
        assert res.failed_count == 0
        assert res.items[0].chunk_id == chunks[0].chunk_id
        assert res.items[1].chunk_id == chunks[1].chunk_id
        assert len(res.items[0].embedding or []) == 768
        assert recorded_calls[0]["model"] == "gemini-embedding-001"
        assert recorded_calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"  # type: ignore[union-attr]
        assert recorded_calls[0]["config"].output_dimensionality == 768  # type: ignore[union-attr]

    def test_oversized_chunk_is_explicitly_skipped_without_truncation(self) -> None:
        class _FakeModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=_fake_vec(768)) for _ in contents]
                )

        svc = GeminiEmbeddingService(
            _settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FakeModels()),
        )
        doc_id = uuid.uuid4()
        valid_c = _make_chunk(0, "Valid short chunk", token_count=3, doc_id=doc_id)
        oversized_c = _make_chunk(1, "Too big", token_count=2500, doc_id=doc_id)

        res = svc.embed_chunks([valid_c, oversized_c])
        assert res.succeeded_count == 1
        assert res.failed_count == 1
        assert res.items[0].status == EmbeddingStatus.SUCCESS
        assert res.items[1].status == EmbeddingStatus.SKIPPED_OVERSIZED
        assert res.items[1].embedding is None

    def test_multiple_groups_preserve_order_and_handle_partial_failure(self) -> None:
        class _PartialModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                if "FAIL_GROUP" in contents[0]:
                    return SimpleNamespace(embeddings=[])  # count mismatch -> validation error
                return SimpleNamespace(
                    embeddings=[SimpleNamespace(values=_fake_vec(16, 0.2)) for _ in contents]
                )

        cfg = EmbeddingConfig(dimensions=16, batch_size=2, max_retries=0, max_concurrency=2)
        svc = GeminiEmbeddingService(
            _settings(max_retries=0),
            config=cfg,
            client_factory=lambda _k, _t: SimpleNamespace(models=_PartialModels()),
        )
        doc_id = uuid.uuid4()
        chunks = [
            _make_chunk(0, "OK_0", doc_id=doc_id),
            _make_chunk(1, "OK_1", doc_id=doc_id),
            _make_chunk(2, "FAIL_GROUP_2", doc_id=doc_id),
            _make_chunk(3, "FAIL_GROUP_3", doc_id=doc_id),
            _make_chunk(4, "OK_4", doc_id=doc_id),
        ]
        res = svc.embed_chunks(chunks)
        assert [item.chunk_index for item in res.items] == [0, 1, 2, 3, 4]
        assert res.succeeded_count == 3
        assert res.failed_count == 2
        assert res.failed_chunk_ids() == [chunks[2].chunk_id, chunks[3].chunk_id]


class TestRetryAndRateLimits:
    @pytest.mark.parametrize("status_code", [429, 500, 503])
    def test_retries_transient_http_errors_and_succeeds(self, status_code: int) -> None:
        calls = 0

        class _TransientError(Exception):
            def __init__(self, code: int) -> None:
                self.code = code

        class _FlakyModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                nonlocal calls
                calls += 1
                if calls < 3:
                    raise _TransientError(status_code)
                return SimpleNamespace(embeddings=[SimpleNamespace(values=_fake_vec(8))])

        sleeps: list[float] = []
        cfg = EmbeddingConfig(dimensions=8, max_retries=2, retry_base_seconds=0.5)
        svc = GeminiEmbeddingService(
            _settings(),
            config=cfg,
            client_factory=lambda _k, _t: SimpleNamespace(models=_FlakyModels()),
            sleep_fn=sleeps.append,
        )
        res = svc.embed_chunks([_make_chunk()])
        assert calls == 3
        assert len(sleeps) == 2
        assert res.succeeded_count == 1

    def test_retries_timeout_and_network_up_to_limit(self) -> None:
        calls = 0

        class _TimeoutModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                nonlocal calls
                calls += 1
                raise TimeoutError("timed out")

        cfg = EmbeddingConfig(dimensions=8, max_retries=2, retry_base_seconds=0.1)
        svc = GeminiEmbeddingService(
            _settings(),
            config=cfg,
            client_factory=lambda _k, _t: SimpleNamespace(models=_TimeoutModels()),
            sleep_fn=lambda _: None,
        )
        res = svc.embed_chunks([_make_chunk()])
        assert calls == 3
        assert res.failed_count == 1
        assert "TimeoutError" in (res.items[0].error_message or "")

    @pytest.mark.parametrize("status_code", [400, 401, 403, 404])
    def test_does_not_retry_permanent_client_errors_and_hides_key(self, status_code: int) -> None:
        calls = 0

        class _ClientError(Exception):
            def __init__(self, code: int) -> None:
                self.code = code

        class _BadClientModels:
            def embed_content(self, *, model: str, contents: list[str], config: object) -> object:
                nonlocal calls
                calls += 1
                raise _ClientError(status_code)

        cfg = EmbeddingConfig(dimensions=8, max_retries=3)
        svc = GeminiEmbeddingService(
            _settings(api_key="super-secret-key-xyz"),
            config=cfg,
            client_factory=lambda _k, _t: SimpleNamespace(models=_BadClientModels()),
            sleep_fn=lambda _: None,
        )
        res = svc.embed_chunks([_make_chunk()])
        assert calls == 1
        assert res.failed_count == 1
        assert "super-secret-key-xyz" not in (res.items[0].error_message or "")
