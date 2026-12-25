"""Centralized application exceptions and FastAPI exception handlers."""

from typing import Any

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.core.logging import get_logger

logger = get_logger(__name__)


class AppException(Exception):
    """Base application exception with structured HTTP error metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "APPLICATION_ERROR",
        headers: dict[str, str] | None = None,
        details: Any = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code
        self.headers = headers
        self.details = details


class AuthenticationError(AppException):
    """Raised when authentication fails or credentials are missing/invalid."""

    def __init__(self, message: str = "Authentication failed.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="AUTHENTICATION_ERROR",
            headers={"WWW-Authenticate": "Bearer"},
        )


class AuthorizationError(AppException):
    """Raised when an authenticated user lacks permission for an action."""

    def __init__(self, message: str = "You do not have permission to perform this action.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="AUTHORIZATION_ERROR",
        )


class ResourceNotFoundError(AppException):
    """Raised when a requested resource cannot be found."""

    def __init__(self, message: str = "Requested resource was not found.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="RESOURCE_NOT_FOUND",
        )


class ConflictError(AppException):
    """Raised when a resource conflicts with an existing record."""

    def __init__(self, message: str = "Resource already exists.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="CONFLICT_ERROR",
        )


class DatabaseError(AppException):
    """Raised when a database operation or connectivity check fails."""

    def __init__(self, message: str = "Database service is currently unavailable.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="DATABASE_ERROR",
        )


class InvalidFileError(AppException):
    """Raised when an uploaded file is empty, malformed, or fails content validation."""

    def __init__(self, message: str = "Invalid or malformed file.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="INVALID_FILE",
        )


class PayloadTooLargeError(AppException):
    """Raised when an uploaded file exceeds MAX_UPLOAD_SIZE_BYTES."""

    def __init__(self, message: str = "Uploaded file exceeds the maximum allowed size.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            error_code="FILE_TOO_LARGE",
        )


class UnsupportedMediaTypeError(AppException):
    """Raised when an uploaded file has an unsupported extension or content type."""

    def __init__(self, message: str = "Unsupported file format.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            error_code="UNSUPPORTED_FILE_TYPE",
        )


class StorageError(AppException):
    """Raised when a file storage operation fails."""

    def __init__(self, message: str = "File storage operation failed.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="STORAGE_ERROR",
        )


class ExtractionError(AppException):
    """Base exception for document extraction orchestration and routing failures."""

    def __init__(
        self,
        message: str = "Document extraction failed.",
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "EXTRACTION_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class ExtractorRegistrationError(ExtractionError):
    """Raised when registering an invalid or conflicting document extractor."""

    def __init__(self, message: str = "Invalid extractor registration.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EXTRACTOR_REGISTRATION_ERROR",
        )


class ExtractorNotFoundError(ExtractionError):
    """Raised when no extractor is registered for a supported document type."""

    def __init__(self, message: str = "No extractor is registered for this document type.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            error_code="EXTRACTOR_NOT_FOUND",
        )


class DocumentFileMissingError(ExtractionError):
    """Raised when the stored file for a document record cannot be found."""

    def __init__(self, message: str = "Stored document file is missing.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="DOCUMENT_FILE_MISSING",
        )


class InconsistentDocumentMetadataError(ExtractionError):
    """Raised when persisted document metadata conflicts with the stored file."""

    def __init__(
        self, message: str = "Document metadata is inconsistent with the stored file."
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="INCONSISTENT_DOCUMENT_METADATA",
        )


class ChunkingError(AppException):
    """Base exception for Phase 5.2 document chunking failures."""

    def __init__(
        self,
        message: str = "Document chunking failed.",
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "CHUNKING_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class ChunkingStrategyRegistrationError(ChunkingError):
    """Raised when registering an invalid or conflicting chunking strategy."""

    def __init__(self, message: str = "Invalid chunking strategy registration.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="CHUNKING_STRATEGY_REGISTRATION_ERROR",
        )


class ChunkingStrategyNotFoundError(ChunkingError):
    """Raised when no chunking strategy is registered for a requested type."""

    def __init__(
        self, message: str = "No chunking strategy is registered for this content type."
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            error_code="CHUNKING_STRATEGY_NOT_FOUND",
        )


class EmbeddingError(AppException):
    """Base exception for Phase 6.1 embedding generation failures."""

    def __init__(
        self,
        message: str = "Embedding generation failed.",
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "EMBEDDING_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class EmbeddingConfigurationError(EmbeddingError):
    """Raised when embedding configuration or API credentials are missing/invalid."""

    def __init__(self, message: str = "Embedding configuration is invalid or missing.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="EMBEDDING_CONFIGURATION_ERROR",
        )


class EmbeddingValidationError(EmbeddingError):
    """Raised when embedding inputs or returned vectors fail validation."""

    def __init__(self, message: str = "Embedding validation failed.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="EMBEDDING_VALIDATION_ERROR",
        )


class VectorStoreError(AppException):
    """Base exception for Phase 6.2 ChromaDB vector store operations."""

    def __init__(
        self,
        message: str = "Vector store operation failed.",
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "VECTOR_STORE_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class VectorStoreInitializationError(VectorStoreError):
    """Raised when ChromaDB persistent client or collection initialization fails."""

    def __init__(self, message: str = "Failed to initialize vector store.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="VECTOR_STORE_INITIALIZATION_ERROR",
        )


class VectorStoreValidationError(VectorStoreError):
    """Raised when vector records or metadata fail ChromaDB validation."""

    def __init__(self, message: str = "Vector store record validation failed.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="VECTOR_STORE_VALIDATION_ERROR",
        )


class RetrievalError(AppException):
    """Base exception for Phase 7 retrieval failures."""

    def __init__(
        self,
        message: str = "Retrieval operation failed.",
        *,
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        error_code: str = "RETRIEVAL_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class RetrievalValidationError(RetrievalError):
    """Raised when retrieval query or parameters are invalid."""

    def __init__(self, message: str = "Invalid retrieval request.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="RETRIEVAL_VALIDATION_ERROR",
        )


class RetrievalEligibilityError(RetrievalError):
    """Raised when requested documents are not yet eligible for retrieval."""

    def __init__(
        self, message: str = "One or more requested documents are not indexed for retrieval."
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_409_CONFLICT,
            error_code="DOCUMENT_NOT_RETRIEVABLE",
        )


class BM25IndexError(RetrievalError):
    """Raised when BM25 index construction, validation, or lookup fails."""

    def __init__(
        self, message: str = "Sparse retrieval index operation failed."
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="BM25_INDEX_ERROR",
        )


class GenerationError(AppException):
    """Base exception for Phase 8 LLM generation and RAG pipeline failures."""

    def __init__(
        self,
        message: str = "Answer generation failed.",
        *,
        status_code: int = status.HTTP_502_BAD_GATEWAY,
        error_code: str = "GENERATION_ERROR",
        details: Any = None,
    ) -> None:
        super().__init__(
            message=message,
            status_code=status_code,
            error_code=error_code,
            details=details,
        )


class GenerationConfigurationError(GenerationError):
    """Raised when Gemini generation configuration or API key is missing/invalid."""

    def __init__(self, message: str = "Gemini generation configuration is invalid.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="GENERATION_CONFIGURATION_ERROR",
        )


class GenerationValidationError(GenerationError):
    """Raised when generation prompt, token budget, or parameters are invalid."""

    def __init__(self, message: str = "Invalid generation request.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            error_code="GENERATION_VALIDATION_ERROR",
        )


class GenerationRateLimitError(GenerationError):
    """Raised when Gemini generation hits rate limits or quota exhaustion."""

    def __init__(
        self, message: str = "Gemini generation rate limit or quota exceeded."
    ) -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            error_code="GENERATION_RATE_LIMIT",
        )


class GenerationTimeoutError(GenerationError):
    """Raised when Gemini generation times out."""

    def __init__(self, message: str = "Gemini generation request timed out.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            error_code="GENERATION_TIMEOUT",
        )


class CitationValidationError(GenerationError):
    """Raised when citation construction or verification encounters invalid data."""

    def __init__(self, message: str = "Citation validation failed.") -> None:
        super().__init__(
            message=message,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="CITATION_VALIDATION_ERROR",
        )


def _build_error_payload(
    *,
    code: str,
    message: str,
    details: Any = None,
) -> dict[str, Any]:
    """Construct a consistent JSON error payload."""
    error_body: dict[str, Any] = {
        "code": code,
        "message": message,
    }
    if details is not None:
        error_body["details"] = details
    return {"error": error_body}


async def app_exception_handler(request: Request, exc: AppException) -> JSONResponse:
    """Handle domain and infrastructure AppException instances."""
    logger.warning(
        "Application error on %s %s: code=%s status=%s",
        request.method,
        request.url.path,
        exc.error_code,
        exc.status_code,
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=_build_error_payload(
            code=exc.error_code,
            message=exc.message,
            details=exc.details,
        ),
        headers=exc.headers,
    )


async def validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Handle FastAPI request validation errors without leaking raw input values."""
    sanitized_errors = [
        {
            "location": [str(part) for part in err.get("loc", ())],
            "message": err.get("msg", "Invalid value."),
            "type": err.get("type", "validation_error"),
        }
        for err in exc.errors()
    ]
    logger.warning(
        "Validation error on %s %s (%d field error(s))",
        request.method,
        request.url.path,
        len(sanitized_errors),
    )
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content=_build_error_payload(
            code="VALIDATION_ERROR",
            message="Request validation failed.",
            details=sanitized_errors,
        ),
    )


async def http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Handle Starlette/FastAPI HTTPException instances consistently."""
    logger.warning(
        "HTTP error on %s %s: status=%s",
        request.method,
        request.url.path,
        exc.status_code,
    )
    message = exc.detail if isinstance(exc.detail, str) else "HTTP request error."
    return JSONResponse(
        status_code=exc.status_code,
        content=_build_error_payload(
            code=f"HTTP_{exc.status_code}",
            message=message,
        ),
        headers=exc.headers,
    )


async def sqlalchemy_exception_handler(
    request: Request,
    exc: SQLAlchemyError,
) -> JSONResponse:
    """Handle unhandled SQLAlchemy errors without exposing database internals."""
    logger.error(
        "Database error on %s %s: %s",
        request.method,
        request.url.path,
        exc.__class__.__name__,
    )
    return JSONResponse(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        content=_build_error_payload(
            code="DATABASE_ERROR",
            message="A database error occurred. Please try again later.",
        ),
    )


async def unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Handle unexpected server errors safely without returning stack traces."""
    logger.exception(
        "Unhandled exception on %s %s",
        request.method,
        request.url.path,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_build_error_payload(
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal server error occurred.",
        ),
    )


def register_exception_handlers(app: FastAPI) -> None:
    """Register all centralized exception handlers on the FastAPI application."""
    app.add_exception_handler(AppException, app_exception_handler)  # type: ignore[arg-type]
    app.add_exception_handler(
        RequestValidationError,
        validation_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(
        StarletteHTTPException,
        http_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(
        SQLAlchemyError,
        sqlalchemy_exception_handler,  # type: ignore[arg-type]
    )
    app.add_exception_handler(Exception, unhandled_exception_handler)
