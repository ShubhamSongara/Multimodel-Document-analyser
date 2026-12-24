"""Gemini Vision service for multimodal image understanding using google-genai."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_VISION_MIME_TYPES = frozenset({"image/png", "image/jpeg"})
DEFAULT_VISION_PROMPT = (
    "Describe the visual content of this image concisely and accurately for document analysis. "
    "Include any charts, diagrams, tables, labels, or structural context visible."
)


@dataclass(frozen=True, slots=True)
class VisionResult:
    """Normalized output from a visual understanding service."""

    description: str | None = None
    model: str | None = None
    warnings: list[str] = field(default_factory=list)
    failed: bool = False


class VisionService(ABC):
    """Abstract interface for image visual understanding services."""

    @abstractmethod
    def describe_image(self, *, image_path: Path, mime_type: str) -> VisionResult:
        """Generate a visual description and context for an image file."""


class GeminiVisionService(VisionService):
    """Image understanding via the official google-genai SDK."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._client_factory = client_factory

    def _build_client(self, api_key: str) -> Any:
        if self._client_factory is not None:
            return self._client_factory(api_key, self._settings.GEMINI_TIMEOUT_SECONDS)

        from google import genai
        from google.genai import types

        timeout_ms = int(self._settings.GEMINI_TIMEOUT_SECONDS * 1000)
        return genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def describe_image(self, *, image_path: Path, mime_type: str) -> VisionResult:
        """Send an image to Gemini Vision with bounded retries and safe error handling."""
        normalized_mime = mime_type.strip().lower()
        if normalized_mime not in SUPPORTED_VISION_MIME_TYPES:
            return VisionResult(
                warnings=[f"Gemini Vision unsupported image MIME type: {normalized_mime}."],
                failed=True,
            )

        api_key = (self._settings.GEMINI_API_KEY or "").strip()
        if not api_key:
            return VisionResult(
                warnings=["Gemini Vision skipped: GEMINI_API_KEY is not configured."],
                failed=False,
            )

        try:
            image_bytes = image_path.read_bytes()
        except OSError as exc:
            logger.warning("Failed reading image for Gemini Vision (%s).", exc.__class__.__name__)
            return VisionResult(
                warnings=["Failed to read image file for Gemini Vision."],
                failed=True,
            )

        if not image_bytes:
            return VisionResult(
                warnings=["Image file is empty; cannot run Gemini Vision."],
                failed=True,
            )

        from google.genai import types

        client = self._build_client(api_key)
        attempts = self._settings.GEMINI_MAX_RETRIES + 1
        last_error_name = "UnknownError"

        for attempt in range(1, attempts + 1):
            try:
                response = client.models.generate_content(
                    model=self._settings.GEMINI_VISION_MODEL,
                    contents=[
                        types.Part.from_bytes(data=image_bytes, mime_type=normalized_mime),
                        DEFAULT_VISION_PROMPT,
                    ],
                )
                text = (getattr(response, "text", None) or "").strip()
                if not text:
                    return VisionResult(
                        model=self._settings.GEMINI_VISION_MODEL,
                        warnings=["Gemini Vision returned an empty description."],
                        failed=True,
                    )
                return VisionResult(
                    description=text,
                    model=self._settings.GEMINI_VISION_MODEL,
                )
            except Exception as exc:
                last_error_name = exc.__class__.__name__
                status_code = getattr(exc, "code", None)
                is_non_retryable = isinstance(status_code, int) and status_code in {
                    400,
                    401,
                    403,
                    404,
                }
                logger.warning(
                    "Gemini Vision attempt %d/%d failed (%s, code=%s).",
                    attempt,
                    attempts,
                    last_error_name,
                    status_code,
                )
                if is_non_retryable:
                    return VisionResult(
                        model=self._settings.GEMINI_VISION_MODEL,
                        warnings=[
                            f"Gemini Vision request failed ({last_error_name}, code={status_code})."
                        ],
                        failed=True,
                    )

        return VisionResult(
            model=self._settings.GEMINI_VISION_MODEL,
            warnings=[
                f"Gemini Vision request failed after {attempts} attempt(s) ({last_error_name})."
            ],
            failed=True,
        )
