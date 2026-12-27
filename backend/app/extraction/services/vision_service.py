"""Gemini Vision service for multimodal image understanding using google-genai."""

import random
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.extraction.image_metadata import prepare_vision_image_bytes

logger = get_logger(__name__)

SUPPORTED_VISION_MIME_TYPES = frozenset({"image/png", "image/jpeg"})
DEFAULT_VISION_PROMPT = (
    "Describe this image accurately and concisely for semantic document search.\n"
    "Cover whichever applies:\n"
    "- Main content, subjects, and visual relationships.\n"
    "- Diagrams/flowcharts: diagram type, components, labels, connections, and flow direction.\n"
    "- Charts/graphs: chart type, axes, legend, trends, and visible values.\n"
    "- Tables: headers, columns, rows, and visible values.\n"
    "- Screenshots/UI: application elements, controls, and visible structure.\n"
    "- Photographs: main objects, scene, and visible details.\n"
    "RULES: Only state what is clearly visible. Never invent values or labels. "
    "Explicitly note if any part is blurry or uncertain."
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
    def describe_image(
        self,
        *,
        image_path: Path,
        mime_type: str,
        ocr_context: str | None = None,
    ) -> VisionResult:
        """Generate a visual description and context for an image file."""


class GeminiVisionService(VisionService):
    """Image understanding via the official google-genai SDK."""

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

    def describe_image(
        self,
        *,
        image_path: Path,
        mime_type: str,
        ocr_context: str | None = None,
    ) -> VisionResult:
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
            image_bytes, was_resized = prepare_vision_image_bytes(
                file_path=image_path,
                mime_type=normalized_mime,
            )
        except OSError as exc:
            logger.warning("Failed reading image for Gemini Vision (%s).", exc.__class__.__name__)
            return VisionResult(
                warnings=["Failed to read image file for Gemini Vision."],
                failed=True,
            )

        prompt = DEFAULT_VISION_PROMPT
        if ocr_context and ocr_context.strip():
            prompt = (
                f"{DEFAULT_VISION_PROMPT}\n\n"
                "OCR text already extracted from this image (use as context without "
                f"repeating it verbatim):\n{ocr_context.strip()[:1500]}"
            )

        res = self.analyze_image_bytes(
            image_bytes=image_bytes,
            mime_type=normalized_mime,
            prompt=prompt,
        )
        if was_resized and not res.failed:
            return VisionResult(
                description=res.description,
                model=res.model,
                warnings=[
                    *res.warnings,
                    "Large image was resized in-memory for Vision analysis; original preserved.",
                ],
                failed=res.failed,
            )
        return res

    def analyze_image_bytes(
        self,
        *,
        image_bytes: bytes,
        mime_type: str,
        prompt: str | None = None,
        response_schema: Any = None,
    ) -> VisionResult:
        """Analyze in-memory image bytes via Gemini Vision with bounded retries."""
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

        if not image_bytes:
            return VisionResult(
                warnings=["Image bytes are empty; cannot run Gemini Vision."],
                failed=True,
            )

        from google.genai import types

        client = self._build_client(api_key)
        attempts = self._settings.GEMINI_MAX_RETRIES + 1
        last_error_name = "UnknownError"
        last_exc: Exception | None = None
        active_prompt = (prompt or DEFAULT_VISION_PROMPT).strip()

        gen_config = None
        if response_schema is not None:
            gen_config = types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            )

        for attempt in range(1, attempts + 1):
            try:
                call_kwargs: dict[str, Any] = {
                    "model": self._settings.GEMINI_VISION_MODEL,
                    "contents": [
                        types.Part.from_bytes(data=image_bytes, mime_type=normalized_mime),
                        active_prompt,
                    ],
                }
                if gen_config is not None:
                    call_kwargs["config"] = gen_config
                response = client.models.generate_content(**call_kwargs)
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
                last_exc = exc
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
                if attempt < attempts:
                    self._sleep_fn(0.5 * attempt + random.uniform(0.0, 0.25))

        rate_note = (
            " (rate limit / quota)"
            if getattr(last_exc, "code", None) == 429
            else ""
        )
        return VisionResult(
            model=self._settings.GEMINI_VISION_MODEL,
            warnings=[
                f"Gemini Vision request failed after {attempts} attempt(s) "
                f"({last_error_name}{rate_note})."
            ],
            failed=True,
        )
