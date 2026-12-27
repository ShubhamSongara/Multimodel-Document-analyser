"""Safe image metadata extraction and Vision payload preparation for Stage 10.2."""

import io
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, UnidentifiedImageError

_ORIENTATION_TAG_ID = 274
_MAX_EXIF_VALUE_LEN = 200
_SAFE_EXIF_NAMES = frozenset(
    {
        "Make",
        "Model",
        "DateTime",
        "DateTimeOriginal",
        "Software",
        "ImageDescription",
        "Artist",
        "Copyright",
        "Orientation",
        "XResolution",
        "YResolution",
        "ColorSpace",
    }
)


@dataclass(frozen=True, slots=True)
class ImageMetadataInfo:
    """Normalized image metadata extracted safely from PNG/JPEG files."""

    document_id: uuid.UUID
    original_filename: str
    image_format: str | None
    mime_type: str
    width: int
    height: int
    file_size_bytes: int
    color_mode: str | None
    orientation: int | None = None
    exif: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _sanitize_exif_value(val: Any) -> str | int | float | None:
    if isinstance(val, (int, float)):
        return val
    if isinstance(val, bytes):
        return None
    if hasattr(val, "numerator") and hasattr(val, "denominator"):
        try:
            return round(float(val), 4)
        except Exception:
            return None
    text = str(val).strip()
    if not text:
        return None
    return text[:_MAX_EXIF_VALUE_LEN]


def extract_image_metadata(
    *,
    file_path: Path,
    document_id: uuid.UUID,
    original_filename: str,
    mime_type: str,
    file_size_bytes: int,
) -> ImageMetadataInfo:
    """Validate image integrity and extract dimensions, format, mode, orientation, and EXIF."""
    with Image.open(file_path) as img:
        img.verify()

    warnings: list[str] = []
    exif_data: dict[str, Any] = {}
    orientation: int | None = None

    with Image.open(file_path) as img:
        width, height = img.size
        image_format = img.format
        color_mode = img.mode

        try:
            raw_exif = img.getexif()
            if raw_exif:
                raw_orient = raw_exif.get(_ORIENTATION_TAG_ID)
                if isinstance(raw_orient, int):
                    orientation = raw_orient
                for tag_id, raw_val in raw_exif.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                    if tag_name not in _SAFE_EXIF_NAMES:
                        continue
                    cleaned = _sanitize_exif_value(raw_val)
                    if cleaned is not None:
                        exif_data[tag_name] = cleaned
        except Exception as exc:
            warnings.append(f"EXIF metadata could not be parsed ({exc.__class__.__name__}).")

    return ImageMetadataInfo(
        document_id=document_id,
        original_filename=original_filename,
        image_format=image_format,
        mime_type=mime_type,
        width=width,
        height=height,
        file_size_bytes=file_size_bytes,
        color_mode=color_mode,
        orientation=orientation,
        exif=exif_data,
        warnings=warnings,
    )


def prepare_vision_image_bytes(
    *,
    file_path: Path,
    mime_type: str,
    max_dimension: int = 2048,
) -> tuple[bytes, bool]:
    """Return image bytes for Vision, resizing in-memory only if larger than max_dimension.

    Never modifies the original image file on disk. Returns (image_bytes, was_resized).
    """
    try:
        with Image.open(file_path) as img:
            width, height = img.size
            if max(width, height) <= max_dimension:
                return file_path.read_bytes(), False

            resized = img.copy()
            resized.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            fmt = "PNG" if mime_type.strip().lower() == "image/png" else "JPEG"
            if fmt == "JPEG" and resized.mode not in {"RGB", "L"}:
                resized = resized.convert("RGB")
            resized.save(buf, format=fmt)
            return buf.getvalue(), True
    except (UnidentifiedImageError, OSError, ValueError):
        return file_path.read_bytes(), False
