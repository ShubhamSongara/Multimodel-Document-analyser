"""Unit tests for Batch 9 Gemini Vision integration (mocked SDK responses)."""

import uuid
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from app.core.config import Settings
from app.extraction import DocumentType, ExtractionInput, ExtractionStatus
from app.extraction.extractors.image_extractor import ImageExtractor
from app.extraction.services.ocr_service import OcrLine, OcrPageResult, OcrService
from app.extraction.services.vision_service import GeminiVisionService


class _StubOcr(OcrService):
    def __init__(self, result: OcrPageResult) -> None:
        self._result = result

    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        return self._result

    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        return self._result


def _settings_with_key(api_key: str | None) -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg://test_user:test_pass@localhost:5432/test_db",
        JWT_SECRET_KEY="test-only-jwt-secret-key-at-least-32-chars",
        GEMINI_API_KEY=api_key,
        GEMINI_MAX_RETRIES=1,
    )


def _make_image_input(path: Path) -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.IMAGE,
        file_path=path,
        original_filename=path.name,
        file_extension=".png",
        mime_type="image/png",
        file_size_bytes=path.stat().st_size,
    )


class TestGeminiVisionService:
    def test_skips_gracefully_when_api_key_missing(self, tmp_path: Path) -> None:
        img_path = tmp_path / "chart.png"
        Image.new("RGB", (50, 50), color=(255, 255, 255)).save(img_path)

        service = GeminiVisionService(_settings_with_key(None))
        result = service.describe_image(image_path=img_path, mime_type="image/png")
        assert result.failed is False
        assert result.description is None
        assert "GEMINI_API_KEY" in result.warnings[0]

    def test_generates_description_via_mocked_sdk_and_integrates_with_image_extractor(
        self, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "chart.png"
        Image.new("RGB", (80, 80), color=(255, 255, 255)).save(img_path)

        class _FakeModels:
            def generate_content(self, *, model: str, contents: list[object]) -> SimpleNamespace:
                return SimpleNamespace(text="A bar chart showing Q1 revenue growth.")

        fake_client = SimpleNamespace(models=_FakeModels())
        vision = GeminiVisionService(
            _settings_with_key("fake-test-key"),
            client_factory=lambda _key, _timeout: fake_client,
        )
        ocr = _StubOcr(
            OcrPageResult(
                lines=[OcrLine(text="Q1 Revenue", confidence=0.95, bbox=[5.0, 5.0, 40.0, 20.0])],
                average_confidence=0.95,
            )
        )

        extraction = ImageExtractor(ocr_service=ocr, vision_service=vision).extract(
            _make_image_input(img_path)
        )
        assert extraction.status == ExtractionStatus.SUCCESS
        assert extraction.metadata["vision_enabled"] is True
        assert [s.segment_type for s in extraction.content.segments] == [
            "ocr_text",
            "visual_description",
        ]
        assert "bar chart" in extraction.content.segments[1].text

    def test_retries_and_returns_partial_when_vision_fails_but_ocr_succeeds(
        self, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "diagram.png"
        Image.new("RGB", (80, 80), color=(255, 255, 255)).save(img_path)
        calls = 0

        class _FailingModels:
            def generate_content(self, *, model: str, contents: list[object]) -> SimpleNamespace:
                nonlocal calls
                calls += 1
                raise TimeoutError("API timeout")

        vision = GeminiVisionService(
            _settings_with_key("fake-test-key"),
            client_factory=lambda _key, _timeout: SimpleNamespace(models=_FailingModels()),
        )
        ocr = _StubOcr(
            OcrPageResult(
                lines=[OcrLine(text="Box A", confidence=0.90, bbox=[1.0, 1.0, 20.0, 10.0])],
                average_confidence=0.90,
            )
        )

        extraction = ImageExtractor(ocr_service=ocr, vision_service=vision).extract(
            _make_image_input(img_path)
        )
        assert calls == 2  # 1 initial + 1 retry
        assert extraction.status == ExtractionStatus.PARTIAL
        assert len(extraction.content.segments) == 1
        assert any("Gemini Vision request failed" in w for w in extraction.warnings)

    def test_non_retryable_4xx_error_does_not_retry_and_invalid_inputs_fail_cleanly(
        self, tmp_path: Path
    ) -> None:
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (40, 40), color=(255, 255, 255)).save(img_path)
        calls = 0

        class _ClientError(Exception):
            code = 401

        class _UnauthorizedModels:
            def generate_content(self, *, model: str, contents: list[object]) -> SimpleNamespace:
                nonlocal calls
                calls += 1
                raise _ClientError("API key not valid")

        vision = GeminiVisionService(
            _settings_with_key("invalid-key-value"),
            client_factory=lambda _key, _timeout: SimpleNamespace(models=_UnauthorizedModels()),
        )
        res = vision.describe_image(image_path=img_path, mime_type="image/png")
        assert calls == 1
        assert res.failed is True
        assert "invalid-key-value" not in " ".join(res.warnings)

        bad_mime = vision.describe_image(image_path=img_path, mime_type="image/gif")
        assert bad_mime.failed is True

        empty_path = tmp_path / "empty.png"
        empty_path.write_bytes(b"")
        empty_res = vision.describe_image(image_path=empty_path, mime_type="image/png")
        assert empty_res.failed is True
