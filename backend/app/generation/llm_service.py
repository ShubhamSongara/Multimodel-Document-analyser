"""Phase 8 Stage 8.1 Gemini LLM generation service using google-genai."""

import random
import time
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from app.core.config import Settings, get_settings
from app.core.exceptions import (
    GenerationConfigurationError,
    GenerationError,
    GenerationRateLimitError,
    GenerationTimeoutError,
    GenerationValidationError,
)
from app.core.logging import get_logger
from app.generation.schemas import (
    LLMGenerationConfig,
    LLMGenerationResult,
    LLMTokenUsage,
)

logger = get_logger(__name__)

_FORBIDDEN_GENERATION_MODELS = frozenset({"gemini-embedding-001", "models/gemini-embedding-001"})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def _extract_status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code
    return None


def _is_retryable(exc: Exception) -> bool:
    if isinstance(
        exc,
        (GenerationConfigurationError, GenerationValidationError),
    ):
        return False
    status_code = _extract_status_code(exc)
    if status_code is not None:
        if status_code in _NON_RETRYABLE_STATUS_CODES:
            return False
        if status_code in _RETRYABLE_STATUS_CODES:
            return True
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    name = exc.__class__.__name__.lower()
    return any(tok in name for tok in ("timeout", "connection", "ratelimit", "servererror"))


class GeminiGenerationService:
    """Provider-abstracted Gemini text/structured generation service with bounded retries."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client_factory: Callable[[str, float], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._settings = settings or get_settings()
        self._client_factory = client_factory
        self._sleep_fn = sleep_fn

    def default_config(
        self,
        *,
        max_output_tokens: int | None = None,
    ) -> LLMGenerationConfig:
        """Build validated LLMGenerationConfig from centralized settings."""
        model_name = (self._settings.GEMINI_GENERATION_MODEL or "").strip()
        if not model_name or model_name in _FORBIDDEN_GENERATION_MODELS:
            raise GenerationConfigurationError(
                f"Configured generation model '{model_name}' is invalid for text generation."
            )
        return LLMGenerationConfig(
            model_name=model_name,
            temperature=self._settings.GEMINI_GENERATION_TEMPERATURE,
            max_output_tokens=(
                max_output_tokens
                if max_output_tokens is not None
                else self._settings.GEMINI_GENERATION_MAX_OUTPUT_TOKENS
            ),
            max_context_tokens=self._settings.GEMINI_GENERATION_MAX_CONTEXT_TOKENS,
            timeout_seconds=self._settings.GEMINI_GENERATION_TIMEOUT_SECONDS,
            max_retries=self._settings.GEMINI_GENERATION_MAX_RETRIES,
            retry_base_seconds=self._settings.GEMINI_GENERATION_RETRY_BASE_SECONDS,
        )

    def _get_api_key(self) -> str:
        api_key = (self._settings.GEMINI_API_KEY or "").strip()
        if not api_key:
            raise GenerationConfigurationError(
                "GEMINI_API_KEY is not configured. Add it to backend/.env before generation."
            )
        return api_key

    def _build_client(self, api_key: str, timeout_seconds: float) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, timeout_seconds)

        from google import genai
        from google.genai import types

        timeout_ms = int(timeout_seconds * 1000)
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        config: LLMGenerationConfig | None = None,
        response_schema: type[BaseModel] | None = None,
    ) -> LLMGenerationResult:
        """Generate text or structured JSON from Gemini with retry and error normalization."""
        if not user_prompt or not user_prompt.strip():
            raise GenerationValidationError("Generation user prompt must not be empty.")
        if not system_instruction or not system_instruction.strip():
            raise GenerationValidationError("System instruction must not be empty.")

        cfg = config or self.default_config()
        if cfg.model_name in _FORBIDDEN_GENERATION_MODELS:
            raise GenerationConfigurationError(
                f"Model '{cfg.model_name}' is an embedding model and cannot generate answers."
            )

        api_key = self._get_api_key()
        client = self._build_client(api_key, cfg.timeout_seconds)

        from google.genai import types

        gen_config_kwargs: dict[str, Any] = {
            "system_instruction": system_instruction,
            "temperature": cfg.temperature,
            "max_output_tokens": cfg.max_output_tokens,
        }
        if response_schema is not None:
            gen_config_kwargs["response_mime_type"] = "application/json"
            gen_config_kwargs["response_schema"] = response_schema

        gen_config = types.GenerateContentConfig(**gen_config_kwargs)

        attempts = cfg.max_retries + 1
        last_exc: Exception | None = None

        for attempt in range(attempts):
            try:
                response = client.models.generate_content(
                    model=cfg.model_name,
                    contents=user_prompt,
                    config=gen_config,
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    raise GenerationError("Gemini returned an empty generation response.")

                usage_raw = getattr(response, "usage_metadata", None)
                usage = LLMTokenUsage(
                    prompt_tokens=getattr(usage_raw, "prompt_token_count", None),
                    output_tokens=getattr(usage_raw, "candidates_token_count", None),
                    total_tokens=getattr(usage_raw, "total_token_count", None),
                )

                finish_reason = None
                candidates = getattr(response, "candidates", None) or []
                if candidates:
                    fr = getattr(candidates[0], "finish_reason", None)
                    finish_reason = str(fr) if fr is not None else None

                logger.info(
                    "Gemini generation succeeded model=%s output_tokens=%s finish_reason=%s",
                    cfg.model_name,
                    usage.output_tokens,
                    finish_reason,
                )
                return LLMGenerationResult(
                    text=text,
                    model=cfg.model_name,
                    finish_reason=finish_reason,
                    token_usage=usage,
                    metadata={"attempts": attempt + 1},
                )
            except GenerationError:
                raise
            except Exception as exc:
                last_exc = exc
                status_code = _extract_status_code(exc)
                if not _is_retryable(exc) or attempt >= attempts - 1:
                    logger.warning(
                        "Gemini generation failed model=%s status=%s error=%s attempt=%d/%d",
                        cfg.model_name,
                        status_code,
                        exc.__class__.__name__,
                        attempt + 1,
                        attempts,
                    )
                    if status_code == 429 or "ratelimit" in exc.__class__.__name__.lower():
                        raise GenerationRateLimitError(
                            "Gemini rate limit or quota exhausted during generation."
                        ) from exc
                    if isinstance(exc, TimeoutError) or "timeout" in exc.__class__.__name__.lower():
                        raise GenerationTimeoutError(
                            "Gemini generation timed out before completing."
                        ) from exc
                    raise GenerationError(
                        f"Gemini generation failed ({exc.__class__.__name__})."
                    ) from exc

                delay = cfg.retry_base_seconds * (2**attempt) + random.uniform(
                    0.0, 0.25 * cfg.retry_base_seconds
                )
                self._sleep_fn(delay)

        raise GenerationError(
            f"Gemini generation failed after {attempts} attempt(s) "
            f"({last_exc.__class__.__name__ if last_exc else 'UnknownError'})."
        )
