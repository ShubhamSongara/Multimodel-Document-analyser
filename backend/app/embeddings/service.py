"""Gemini Embedding API service (gemini-embedding-001) using google-genai."""

import random
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from app.chunking.metadata_schemas import ChunkMetadata, ChunkMetadataResult
from app.chunking.tokenizer import EstimatedTokenCounter, TokenCounter
from app.core.config import Settings, get_settings
from app.core.exceptions import (
    EmbeddingConfigurationError,
    EmbeddingValidationError,
)
from app.core.logging import get_logger
from app.embeddings.schemas import (
    ChunkEmbeddingItem,
    EmbeddingBatchResult,
    EmbeddingConfig,
    EmbeddingStatus,
)
from app.embeddings.validation import validate_embedding_vector

logger = get_logger(__name__)

_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _is_retryable_exception(exc: Exception) -> bool:
    """Distinguish transient rate-limit/server/network errors from permanent client errors."""
    if isinstance(exc, (EmbeddingConfigurationError, EmbeddingValidationError)):
        return False

    status_code = getattr(exc, "code", None)
    if isinstance(status_code, int):
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True

    exc_name = exc.__class__.__name__.lower()
    if any(tok in exc_name for tok in ("timeout", "connection", "ratelimit", "servererror")):
        return True
    return False


class GeminiEmbeddingService:
    """Generates and validates embeddings for Phase 5.3 chunks via gemini-embedding-001."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        config: EmbeddingConfig | None = None,
        client_factory: Callable[[str, float], Any] | None = None,
        token_counter: TokenCounter | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._config = config or EmbeddingConfig.from_settings(self._settings)
        self._client_factory = client_factory
        self._token_counter = token_counter or EstimatedTokenCounter()
        self._sleep_fn = sleep_fn

    @property
    def config(self) -> EmbeddingConfig:
        """Return the active validated EmbeddingConfig."""
        return self._config

    def _get_api_key(self) -> str:
        api_key = (self._settings.GEMINI_API_KEY or "").strip()
        if not api_key:
            raise EmbeddingConfigurationError(
                "GEMINI_API_KEY is not configured. Add it to backend/.env before "
                "generating embeddings."
            )
        return api_key

    def _build_client(self, api_key: str) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, self._config.timeout_seconds)

        from google import genai
        from google.genai import types

        timeout_ms = int(self._config.timeout_seconds * 1000)
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def _call_embed_group(
        self,
        client: Any,
        group: list[ChunkMetadata],
    ) -> list[ChunkEmbeddingItem]:
        """Embed one batch group via standard online embed_content with retry/backoff."""
        from google.genai import types

        texts = [chunk.content for chunk in group]
        attempts = self._config.max_retries + 1
        last_error = "Unknown embedding error"

        for attempt in range(1, attempts + 1):
            try:
                response = client.models.embed_content(
                    model=self._config.model_name,
                    contents=texts,
                    config=types.EmbedContentConfig(
                        task_type=self._config.task_type,
                        output_dimensionality=self._config.dimensions,
                    ),
                )
                raw_embeddings = getattr(response, "embeddings", None)
                if raw_embeddings is None or not isinstance(raw_embeddings, list):
                    raise EmbeddingValidationError(
                        "Gemini embedding response is missing the embeddings list."
                    )
                if len(raw_embeddings) != len(group):
                    raise EmbeddingValidationError(
                        f"Embedding count mismatch: expected {len(group)}, "
                        f"got {len(raw_embeddings)}."
                    )

                items: list[ChunkEmbeddingItem] = []
                for chunk, raw_emb in zip(group, raw_embeddings, strict=True):
                    raw_values = getattr(raw_emb, "values", None)
                    vector = validate_embedding_vector(
                        raw_values,
                        expected_dimensions=self._config.dimensions,
                    )
                    items.append(
                        ChunkEmbeddingItem(
                            chunk_id=chunk.chunk_id,
                            document_id=chunk.document_id,
                            workspace_id=chunk.workspace_id,
                            user_id=chunk.user_id,
                            chunk_index=chunk.chunk_index,
                            embedding=vector,
                            model_name=self._config.model_name,
                            dimensions=self._config.dimensions,
                            task_type=self._config.task_type,
                            status=EmbeddingStatus.SUCCESS,
                        )
                    )
                return items

            except Exception as exc:
                status_code = getattr(exc, "code", None)
                last_error = (
                    f"{exc.__class__.__name__}"
                    + (f" (code={status_code})" if status_code is not None else "")
                )
                if isinstance(exc, EmbeddingValidationError):
                    last_error = str(exc)

                retryable = _is_retryable_exception(exc)
                logger.warning(
                    "Gemini embedding group (size=%d) attempt %d/%d failed: %s",
                    len(group),
                    attempt,
                    attempts,
                    last_error,
                )
                if not retryable or attempt >= attempts:
                    break

                delay = self._config.retry_base_seconds * (2 ** (attempt - 1))
                jitter = random.uniform(0.0, 0.25 * self._config.retry_base_seconds)
                self._sleep_fn(delay + jitter)

        return [
            ChunkEmbeddingItem(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                workspace_id=chunk.workspace_id,
                user_id=chunk.user_id,
                chunk_index=chunk.chunk_index,
                embedding=None,
                model_name=self._config.model_name,
                dimensions=self._config.dimensions,
                task_type=self._config.task_type,
                status=EmbeddingStatus.FAILED,
                error_message=last_error,
            )
            for chunk in group
        ]

    def embed_chunks(
        self,
        chunks: list[ChunkMetadata],
    ) -> EmbeddingBatchResult:
        """Validate and embed a list of Phase 5.3 ChunkMetadata items."""
        if not chunks:
            return EmbeddingBatchResult(
                model_name=self._config.model_name,
                dimensions=self._config.dimensions,
                task_type=self._config.task_type,
                items=[],
                total_chunks=0,
                succeeded_count=0,
                failed_count=0,
                warnings=[],
            )

        api_key = self._get_api_key()
        client = self._build_client(api_key)

        results_by_pos: dict[int, ChunkEmbeddingItem] = {}
        valid_entries: list[tuple[int, ChunkMetadata]] = []
        warnings: list[str] = []

        for pos, chunk in enumerate(chunks):
            estimated_tokens = max(
                chunk.token_count,
                self._token_counter.count_tokens(chunk.content),
            )
            if estimated_tokens > self._config.max_input_tokens:
                msg = (
                    f"Chunk {chunk.chunk_id} exceeds max_input_tokens="
                    f"{self._config.max_input_tokens} (tokens={estimated_tokens})."
                )
                warnings.append(msg)
                results_by_pos[pos] = ChunkEmbeddingItem(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    workspace_id=chunk.workspace_id,
                    user_id=chunk.user_id,
                    chunk_index=chunk.chunk_index,
                    embedding=None,
                    model_name=self._config.model_name,
                    dimensions=self._config.dimensions,
                    task_type=self._config.task_type,
                    status=EmbeddingStatus.SKIPPED_OVERSIZED,
                    error_message=msg,
                )
            else:
                valid_entries.append((pos, chunk))

        # Partition valid chunks into configurable standard-request groups
        groups: list[list[tuple[int, ChunkMetadata]]] = [
            valid_entries[i : i + self._config.batch_size]
            for i in range(0, len(valid_entries), self._config.batch_size)
        ]

        if len(groups) == 1 or self._config.max_concurrency <= 1:
            for grp in groups:
                grp_items = self._call_embed_group(client, [c for _, c in grp])
                for (pos, _), item in zip(grp, grp_items, strict=True):
                    results_by_pos[pos] = item
        else:
            with ThreadPoolExecutor(max_workers=self._config.max_concurrency) as pool:
                futures = [
                    (grp, pool.submit(self._call_embed_group, client, [c for _, c in grp]))
                    for grp in groups
                ]
                for grp, fut in futures:
                    grp_items = fut.result()
                    for (pos, _), item in zip(grp, grp_items, strict=True):
                        results_by_pos[pos] = item

        ordered_items = [results_by_pos[i] for i in range(len(chunks))]
        succeeded = sum(1 for item in ordered_items if item.status == EmbeddingStatus.SUCCESS)
        failed = len(ordered_items) - succeeded

        first = chunks[0]
        same_doc = all(c.document_id == first.document_id for c in chunks)
        return EmbeddingBatchResult(
            document_id=first.document_id if same_doc else None,
            workspace_id=first.workspace_id if same_doc else None,
            user_id=first.user_id if same_doc else None,
            model_name=self._config.model_name,
            dimensions=self._config.dimensions,
            task_type=self._config.task_type,
            items=ordered_items,
            total_chunks=len(ordered_items),
            succeeded_count=succeeded,
            failed_count=failed,
            warnings=warnings,
        )

    def embed_document_chunks(
        self,
        metadata_result: ChunkMetadataResult,
    ) -> EmbeddingBatchResult:
        """Generate embeddings directly from a Phase 5.3 ChunkMetadataResult."""
        result = self.embed_chunks(metadata_result.chunks)
        return result.model_copy(
            update={
                "document_id": metadata_result.document_id,
                "workspace_id": metadata_result.workspace_id,
                "user_id": metadata_result.user_id,
                "warnings": [*metadata_result.warnings, *result.warnings],
            }
        )

    def embed_query(
        self,
        query: str,
        *,
        task_type: str | None = None,
    ) -> list[float]:
        """Generate and validate a dense query embedding using RETRIEVAL_QUERY."""
        from google.genai import types

        from app.core.exceptions import EmbeddingError
        from app.embeddings.schemas import ALLOWED_EMBEDDING_TASK_TYPES

        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingValidationError("Query text must not be empty.")

        estimated_tokens = self._token_counter.count_tokens(cleaned)
        if estimated_tokens > self._config.max_input_tokens:
            raise EmbeddingValidationError(
                f"Query exceeds max_input_tokens={self._config.max_input_tokens} "
                f"(tokens={estimated_tokens})."
            )

        effective_task_type = (
            task_type.strip().upper()
            if task_type is not None
            else self._settings.GEMINI_EMBEDDING_QUERY_TASK_TYPE.strip().upper()
        )
        if effective_task_type not in ALLOWED_EMBEDDING_TASK_TYPES:
            raise EmbeddingConfigurationError(
                f"Unsupported query embedding task_type: {effective_task_type!r}"
            )

        api_key = self._get_api_key()
        client = self._build_client(api_key)
        attempts = self._config.max_retries + 1
        last_error = "Unknown query embedding error"

        for attempt in range(1, attempts + 1):
            try:
                response = client.models.embed_content(
                    model=self._config.model_name,
                    contents=cleaned,
                    config=types.EmbedContentConfig(
                        task_type=effective_task_type,
                        output_dimensionality=self._config.dimensions,
                    ),
                )
                raw_embeddings = getattr(response, "embeddings", None)
                if not isinstance(raw_embeddings, list) or len(raw_embeddings) != 1:
                    raise EmbeddingValidationError(
                        "Gemini query embedding response must contain exactly one embedding."
                    )
                raw_values = getattr(raw_embeddings[0], "values", None)
                return validate_embedding_vector(
                    raw_values,
                    expected_dimensions=self._config.dimensions,
                )
            except Exception as exc:
                status_code = getattr(exc, "code", None)
                last_error = (
                    f"{exc.__class__.__name__}"
                    + (f" (code={status_code})" if status_code is not None else "")
                )
                if isinstance(exc, (EmbeddingValidationError, EmbeddingConfigurationError)):
                    raise

                retryable = _is_retryable_exception(exc)
                logger.warning(
                    "Gemini query embedding attempt %d/%d failed: %s",
                    attempt,
                    attempts,
                    last_error,
                )
                if not retryable or attempt >= attempts:
                    break

                delay = self._config.retry_base_seconds * (2 ** (attempt - 1))
                jitter = random.uniform(0.0, 0.25 * self._config.retry_base_seconds)
                self._sleep_fn(delay + jitter)

        raise EmbeddingError(f"Query embedding failed ({last_error}).")
