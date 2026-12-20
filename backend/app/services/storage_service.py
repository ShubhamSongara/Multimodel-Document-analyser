"""Secure local filesystem storage service outside the public web root."""

import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

from app.core.config import Settings, get_settings
from app.core.exceptions import StorageError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata for a file persisted in secure storage."""

    stored_filename: str
    storage_key: str


class StorageService:
    """Manages UUID-named file storage with path-traversal and collision protection."""

    def __init__(self, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        self._storage_root = cfg.STORAGE_ROOT.resolve()
        self._documents_dir = (self._storage_root / "documents").resolve()

    @property
    def documents_dir(self) -> Path:
        """Return the resolved directory where document files are stored."""
        return self._documents_dir

    def _ensure_within_documents_dir(self, target: Path) -> Path:
        """Verify that a resolved path stays strictly inside documents_dir."""
        resolved = target.resolve()
        if not resolved.is_relative_to(self._documents_dir) or resolved == self._documents_dir:
            raise StorageError("Invalid storage path.")
        return resolved

    def resolve_storage_key(self, storage_key: str) -> Path:
        """Resolve a stored relative key and verify storage-root containment."""
        if not storage_key or Path(storage_key).is_absolute():
            raise StorageError("Invalid storage reference.")
        candidate = self._storage_root / storage_key
        return self._ensure_within_documents_dir(candidate)

    def store_staged_file(self, staged_path: Path, extension: str) -> StoredFile:
        """Persist a validated staged file using a unique UUID filename and exclusive creation."""
        try:
            self._documents_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.error("Failed to create storage directory (%s).", exc.__class__.__name__)
            staged_path.unlink(missing_ok=True)
            raise StorageError("Failed to initialize document storage.") from exc

        for _ in range(5):
            stored_filename = f"{uuid.uuid4().hex}{extension}"
            destination = self._ensure_within_documents_dir(self._documents_dir / stored_filename)
            try:
                fd = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640)
            except FileExistsError:
                continue
            except OSError as exc:
                logger.error("Failed to open storage destination (%s).", exc.__class__.__name__)
                staged_path.unlink(missing_ok=True)
                raise StorageError("Failed to store uploaded file.") from exc

            try:
                with os.fdopen(fd, "wb") as dest_file, staged_path.open("rb") as src_file:
                    shutil.copyfileobj(src_file, dest_file, length=1024 * 1024)
            except OSError as exc:
                destination.unlink(missing_ok=True)
                logger.error("Failed writing file to storage (%s).", exc.__class__.__name__)
                raise StorageError("Failed to write uploaded file to storage.") from exc
            finally:
                staged_path.unlink(missing_ok=True)

            storage_key = f"documents/{stored_filename}"
            return StoredFile(stored_filename=stored_filename, storage_key=storage_key)

        staged_path.unlink(missing_ok=True)
        raise StorageError("Unable to allocate a unique storage filename.")

    def delete_stored_file_quietly(self, storage_key: str) -> None:
        """Best-effort cleanup of a newly stored file during upload compensation."""
        try:
            target = self.resolve_storage_key(storage_key)
            target.unlink(missing_ok=True)
        except (StorageError, OSError) as exc:
            logger.error("Compensation cleanup failed (%s).", exc.__class__.__name__)

    def stage_delete_file(self, storage_key: str) -> tuple[Path, Path]:
        """Move stored file to a temporary trash path so DB failure can restore it."""
        original = self.resolve_storage_key(storage_key)
        if not original.exists() or not original.is_file():
            raise FileNotFoundError("Stored document file does not exist.")

        trash_path = self._ensure_within_documents_dir(
            self._documents_dir / f".deleting_{uuid.uuid4().hex}_{original.name}"
        )
        try:
            os.replace(original, trash_path)
        except OSError as exc:
            logger.error("Failed to stage file deletion (%s).", exc.__class__.__name__)
            raise StorageError("Failed to delete document file from storage.") from exc

        return original, trash_path

    def restore_staged_delete(self, original: Path, trash_path: Path) -> None:
        """Restore a file from its temporary trash path after a failed DB deletion."""
        try:
            if trash_path.exists():
                os.replace(trash_path, original)
        except OSError as exc:
            logger.error("Failed to restore file after DB rollback (%s).", exc.__class__.__name__)

    def finalize_staged_delete(self, trash_path: Path) -> None:
        """Permanently remove the staged trash file after DB deletion commits."""
        try:
            trash_path.unlink(missing_ok=True)
        except OSError as exc:
            logger.warning("Failed to remove staged trash file (%s).", exc.__class__.__name__)
