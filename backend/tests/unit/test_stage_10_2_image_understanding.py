"""Unit tests for Stage 10.2 Image Understanding (metadata, OCR, Vision, edge cases)."""

import uuid
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from app.core.config import Settings
from app.extraction.extractors.image_extractor import ImageExtractor
from app.extraction.image_metadata import extract_image_metadata, prepare_vision_image_bytes
from app.extraction.schemas import ExtractionStatus
from app.extraction.services.ocr_service import OcrLine, OcrPageResult, OcrService
from app.extraction.services.vision_service import GeminiVisionService, VisionResult
from app.extraction.types import DocumentType, ExtractionInput


def _settings(**overrides) -> Settings:
    base = {
        "APP_NAME": "Test",
        "APP_ENV": "test",
        "DEBUG": False,
        "DATABASE_URL": "postgresql+psycopg://u:p@localhost:5432/d",
        "JWT_SECRET_KEY": "test-only-jwt-secret-key-at-least-32-chars",
        "GEMINI_API_KEY": "fake-key",
        "GEMINI_MAX_RETRIES": 1,
    }
    base.update(overrides)
    return Settings(**base)


def _img_input(path: Path, *, mime_type: str = "image/png") -> ExtractionInput:
    return ExtractionInput(
        document_id=uuid.uuid4(),
        document_type=DocumentType.IMAGE,
        file_path=path,
        original_filename=path.name,
        file_extension=path.suffix,
        mime_type=mime_type,
        file_size_bytes=path.stat().st_size,
    )


class _StubOcr(OcrService):
    def __init__(self, result: OcrPageResult) -> None:
        self._result = result

    def extract_from_path(self, image_path: Path) -> OcrPageResult:
        return self._result

    def extract_from_bytes(self, image_bytes: bytes) -> OcrPageResult:
        return self._result


class TestImageMetadataExtraction:
    """Verify PNG/JPEG metadata, EXIF, orientation, resizing, and corruption handling."""

    def test_png_and_jpeg_with_exif_metadata(self, tmp_path: Path) -> None:
        png_path = tmp_path / "diagram.png"
        Image.new("RGBA", (320, 180), color=(255, 255, 255, 255)).save(png_path)
        meta_png = extract_image_metadata(
            file_path=png_path,
            document_id=uuid.uuid4(),
            original_filename="diagram.png",
            mime_type="image/png",
            file_size_bytes=png_path.stat().st_size,
        )
        assert meta_png.width == 320
        assert meta_png.height == 180
        assert meta_png.image_format == "PNG"
        assert meta_png.color_mode == "RGBA"
        assert meta_png.orientation is None

        jpg_path = tmp_path / "photo.jpg"
        img = Image.new("RGB", (640, 480), color=(10, 20, 30))
        exif = Image.Exif()
        exif[274] = 6  # Orientation = 6 (90 CW)
        exif[271] = "TestCam"  # Make
        img.save(jpg_path, format="JPEG", exif=exif)
        meta_jpg = extract_image_metadata(
            file_path=jpg_path,
            document_id=uuid.uuid4(),
            original_filename="photo.jpg",
            mime_type="image/jpeg",
            file_size_bytes=jpg_path.stat().st_size,
        )
        assert meta_jpg.image_format == "JPEG"
        assert meta_jpg.orientation == 6
        assert meta_jpg.exif.get("Make") == "TestCam"

    def test_large_image_resizing_preserves_original_file(self, tmp_path: Path) -> None:
        big_path = tmp_path / "huge.png"
        Image.new("RGB", (3000, 1500), color="white").save(big_path)
        orig_bytes = big_path.read_bytes()

        vision_bytes, was_resized = prepare_vision_image_bytes(
            file_path=big_path,
            mime_type="image/png",
            max_dimension=1024,
        )
        assert was_resized is True
        assert len(vision_bytes) < len(orig_bytes)
        assert big_path.read_bytes() == orig_bytes


class TestImageUnderstandingPartialAndErrors:
    """Verify OCR-only, Vision-only, partial failures, and rate-limit handling."""

    def test_ocr_only_vision_only_and_partial_failures(self, tmp_path: Path) -> None:
        img_path = tmp_path / "sample.png"
        Image.new("RGB", (200, 100), color="white").save(img_path)

        # 1. Vision fails (429 rate limit), OCR succeeds -> PARTIAL with OCR preserved
        class _Rate429(Exception):
            code = 429

        class _FailVisionModels:
            def generate_content(self, **_kwargs):
                raise _Rate429("quota")

        vision_429 = GeminiVisionService(
            settings=_settings(),
            client_factory=lambda _k, _t: SimpleNamespace(models=_FailVisionModels()),
            sleep_fn=lambda _s: None,
        )
        ocr_ok = _StubOcr(
            OcrPageResult(
                lines=[
                    OcrLine(
                        text="Pipeline Step 1: Ingest", confidence=0.92, bbox=[0, 0, 50, 10]
                    )
                ],
                average_confidence=0.92,
            )
        )
        res_partial = ImageExtractor(ocr_service=ocr_ok, vision_service=vision_429).extract(
            _img_input(img_path)
        )
        assert res_partial.status == ExtractionStatus.PARTIAL
        assert res_partial.metadata["provenance"]["has_ocr"] is True
        assert res_partial.metadata["provenance"]["vision_failed"] is True
        assert "Pipeline Step 1: Ingest" in res_partial.content.full_text

        # 2. OCR cleanly finds no text (photo), Vision succeeds -> SUCCESS with Vision preserved
        vision_ok = GeminiVisionService(settings=_settings())
        vision_ok.describe_image = lambda **_kw: VisionResult(  # type: ignore[method-assign]
            description="A landscape photograph of a mountain lake.",
            model="gemini-3.5-flash-lite",
        )
        res_vision_only = ImageExtractor(
            ocr_service=_StubOcr(OcrPageResult()),
            vision_service=vision_ok,
        ).extract(_img_input(img_path))
        assert res_vision_only.status == ExtractionStatus.SUCCESS
        assert res_vision_only.metadata["provenance"]["has_vision"] is True
        assert "mountain lake" in res_vision_only.content.full_text

        # 2b. OCR crashes/fails, Vision succeeds -> PARTIAL with Vision preserved
        res_ocr_fail_vision_ok = ImageExtractor(
            ocr_service=_StubOcr(OcrPageResult(failed=True, warnings=["OCR timeout"])),
            vision_service=vision_ok,
        ).extract(_img_input(img_path))
        assert res_ocr_fail_vision_ok.status == ExtractionStatus.PARTIAL

        # 3. Both OCR and Vision fail -> FAILED
        res_both_fail = ImageExtractor(
            ocr_service=_StubOcr(OcrPageResult(failed=True, warnings=["OCR crashed"])),
            vision_service=vision_429,
        ).extract(_img_input(img_path))
        assert res_both_fail.status == ExtractionStatus.FAILED

    def test_corrupted_and_empty_images(self, tmp_path: Path) -> None:
        empty_img = tmp_path / "empty.png"
        empty_img.write_bytes(b"")
        r_empty = ImageExtractor().extract(_img_input(empty_img))
        assert r_empty.status == ExtractionStatus.FAILED

        bad_img = tmp_path / "corrupt.jpg"
        bad_img.write_bytes(b"not-an-image")
        r_bad = ImageExtractor().extract(_img_input(bad_img, mime_type="image/jpeg"))
        assert r_bad.status == ExtractionStatus.FAILED
