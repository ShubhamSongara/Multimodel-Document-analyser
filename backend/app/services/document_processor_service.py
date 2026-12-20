"""Central document extraction orchestration service."""

import uuid

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.document_status import DocumentStatus
from app.core.exceptions import ExtractionError, ResourceNotFoundError
from app.core.logging import get_logger
from app.extraction.detector import DocumentTypeDetector
from app.extraction.factory import create_default_extractor_registry
from app.extraction.registry import ExtractorRegistry
from app.extraction.schemas import ExtractionResult, ExtractionStatus
from app.extraction.types import ExtractionInput
from app.repositories.document_repository import DocumentRepository
from app.services.storage_service import StorageService

logger = get_logger(__name__)


class DocumentProcessor:
    """Orchestrates document lookup, type detection, extractor routing, and validation."""

    def __init__(
        self,
        db: Session,
        registry: ExtractorRegistry | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._db = db
        self._settings = settings or get_settings()
        self._registry = (
            registry
            if registry is not None
            else create_default_extractor_registry(self._settings)
        )
        self._documents = DocumentRepository(db)
        self._storage = StorageService(self._settings)
        self._detector = DocumentTypeDetector(self._storage)

    def process_document(
        self,
        *,
        document_id: uuid.UUID,
        user_id: uuid.UUID,
        update_document_status: bool = False,
    ) -> ExtractionResult:
        """Resolve an owned document, route it to its extractor, and validate the output."""
        document = self._documents.get_by_id_and_user(
            document_id=document_id,
            user_id=user_id,
        )
        if document is None:
            raise ResourceNotFoundError("Document not found.")

        detected = self._detector.detect(document)
        extractor = self._registry.get_extractor(detected.document_type)

        if update_document_status and document.status == DocumentStatus.PENDING_PROCESSING.value:
            self._documents.update_status(document, DocumentStatus.PROCESSING)
            self._db.commit()

        extraction_input = ExtractionInput(
            document_id=document.id,
            document_type=detected.document_type,
            file_path=detected.file_path,
            original_filename=document.original_filename,
            file_extension=detected.normalized_extension,
            mime_type=document.mime_type,
            file_size_bytes=document.file_size_bytes,
            checksum=document.checksum,
        )

        logger.info(
            "Routing document id=%s type=%s to extractor=%s",
            document.id,
            detected.document_type.value,
            extractor.name,
        )

        try:
            raw_result = extractor.extract(extraction_input)
        except ExtractionError:
            if update_document_status and document.status == DocumentStatus.PROCESSING.value:
                self._documents.update_status(document, DocumentStatus.FAILED)
                self._db.commit()
            raise
        except Exception as exc:
            logger.exception(
                "Extractor %s failed unexpectedly for document id=%s",
                extractor.name,
                document.id,
            )
            if update_document_status and document.status == DocumentStatus.PROCESSING.value:
                self._documents.update_status(document, DocumentStatus.FAILED)
                self._db.commit()
            raise ExtractionError(
                f"Extractor '{extractor.name}' failed to process document."
            ) from exc

        try:
            result = (
                raw_result
                if isinstance(raw_result, ExtractionResult)
                else ExtractionResult.model_validate(raw_result)
            )
        except ValidationError as exc:
            logger.error(
                "Extractor %s returned invalid output for document id=%s",
                extractor.name,
                document.id,
            )
            if update_document_status and document.status == DocumentStatus.PROCESSING.value:
                self._documents.update_status(document, DocumentStatus.FAILED)
                self._db.commit()
            raise ExtractionError(
                f"Extractor '{extractor.name}' returned an invalid extraction result."
            ) from exc

        if result.document_id != document.id:
            if update_document_status and document.status == DocumentStatus.PROCESSING.value:
                self._documents.update_status(document, DocumentStatus.FAILED)
                self._db.commit()
            raise ExtractionError("Extraction result document_id does not match input document.")

        if result.file_type != detected.document_type:
            if update_document_status and document.status == DocumentStatus.PROCESSING.value:
                self._documents.update_status(document, DocumentStatus.FAILED)
                self._db.commit()
            raise ExtractionError("Extraction result file_type does not match detected type.")

        if update_document_status and document.status == DocumentStatus.PROCESSING.value:
            target_status = (
                DocumentStatus.FAILED
                if result.status == ExtractionStatus.FAILED
                else DocumentStatus.COMPLETED
            )
            self._documents.update_status(document, target_status)
            self._db.commit()

        return result
