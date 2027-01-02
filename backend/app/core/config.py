"""Application configuration using Pydantic Settings."""

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
PROJECT_ROOT = BACKEND_DIR.parent
ENV_FILE_PATH = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Centralized application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE_PATH,
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # Application
    APP_NAME: str = "Multimodal RAG Document Analyser"
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False

    # API
    API_V1_PREFIX: str = "/api/v1"
    API_VERSION: str = "0.1.0"

    # Database
    DATABASE_URL: str = Field(..., description="SQLAlchemy PostgreSQL connection URL.")

    # Authentication Foundation (used in Stage 1.4)
    JWT_SECRET_KEY: SecretStr = Field(..., description="Secret key used to sign JWT tokens.")
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=15, gt=0)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, gt=0)

    # CORS
    FRONTEND_ORIGINS: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:5173"],
    )

    # Cookies & CSRF
    COOKIE_SECURE: bool = False
    COOKIE_HTTP_ONLY: bool = True
    COOKIE_SAME_SITE: Literal["lax", "strict", "none"] = "lax"
    AUTH_COOKIE_NAME: str = "refresh_token"
    AUTH_COOKIE_PATH: str = "/api/v1/auth"
    AUTH_COOKIE_DOMAIN: str | None = None
    CSRF_ORIGIN_VALIDATION: bool = True

    # Logging
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    # Document Upload & Storage (Phase 3 Stage 2)
    STORAGE_ROOT: Path = PROJECT_ROOT / "storage"
    MAX_UPLOAD_SIZE_BYTES: int = Field(
        default=25 * 1024 * 1024,
        gt=0,
        description="Maximum allowed upload size in bytes (default: 25 MiB).",
    )
    UPLOAD_CHUNK_SIZE_BYTES: int = Field(
        default=1024 * 1024,
        gt=0,
        description="Chunk size in bytes when streaming uploaded files (default: 1 MiB).",
    )

    # Phase 4 & 10.1 — Document Extraction, OCR & PDF Intelligence
    OCR_MIN_CONFIDENCE: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Minimum OCR confidence score below which low-confidence warnings are emitted.",
    )
    PDF_RENDER_DPI: int = Field(default=200, ge=72, le=400)
    PDF_MIN_NATIVE_TEXT_CHARS: int = Field(default=30, ge=0, le=1000)
    PDF_SCANNED_IMAGE_COVERAGE_THRESHOLD: float = Field(default=0.35, ge=0.05, le=1.0)
    PDF_VISION_ENABLED: bool = True
    PDF_VISION_MIN_OCR_CONFIDENCE: float = Field(default=0.65, ge=0.0, le=1.0)
    PDF_VISION_MAX_PAGES_PER_DOC: int = Field(default=10, ge=1, le=100)
    GEMINI_API_KEY: str | None = Field(
        default=None,
        description="Google Gemini API key for Vision (optional for non-vision formats).",
    )
    GEMINI_VISION_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    GEMINI_MAX_RETRIES: int = Field(default=2, ge=0, le=5)

    # Phase 6.1 — Gemini Embeddings
    GEMINI_EMBEDDING_MODEL: str = "gemini-embedding-001"
    GEMINI_EMBEDDING_DIMENSIONS: int = Field(default=768, ge=1, le=3072)
    GEMINI_EMBEDDING_TASK_TYPE: str = "RETRIEVAL_DOCUMENT"
    GEMINI_EMBEDDING_QUERY_TASK_TYPE: str = "RETRIEVAL_QUERY"
    GEMINI_EMBEDDING_MAX_INPUT_TOKENS: int = Field(default=2048, ge=1, le=8192)
    GEMINI_EMBEDDING_BATCH_SIZE: int = Field(default=20, ge=1, le=100)
    GEMINI_EMBEDDING_RETRY_BASE_SECONDS: float = Field(default=1.0, gt=0.0, le=30.0)
    GEMINI_EMBEDDING_MAX_CONCURRENCY: int = Field(default=2, ge=1, le=16)

    # Phase 7.1 — Dense Retrieval
    RETRIEVAL_DEFAULT_TOP_K: int = Field(default=5, ge=1, le=50)
    RETRIEVAL_MAX_TOP_K: int = Field(default=20, ge=1, le=100)
    RETRIEVAL_MAX_QUERY_LENGTH: int = Field(default=4000, ge=1, le=32000)

    # Phase 7.2 — Sparse Retrieval (BM25)
    BM25_K1: float = Field(default=1.5, gt=0.0, le=10.0)
    BM25_B: float = Field(default=0.75, ge=0.0, le=1.0)
    BM25_MAX_CACHED_WORKSPACES: int = Field(default=64, ge=1, le=1000)

    # Phase 7.3 & 7.4 — Hybrid Retrieval & RRF
    RRF_K: int = Field(default=60, ge=1, le=1000)
    HYBRID_BRANCH_TOP_K_MULTIPLIER: int = Field(default=2, ge=1, le=10)
    HYBRID_ALLOW_PARTIAL_DEFAULT: bool = False

    # Phase 8 — LLM Answer Generation & Citations
    GEMINI_GENERATION_MODEL: str = "gemini-3.5-flash-lite"
    GEMINI_GENERATION_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    GEMINI_GENERATION_MAX_OUTPUT_TOKENS: int = Field(default=1024, ge=64, le=8192)
    GEMINI_GENERATION_MAX_CONTEXT_TOKENS: int = Field(default=12000, ge=512, le=1000000)
    GEMINI_GENERATION_TIMEOUT_SECONDS: float = Field(default=30.0, gt=0.0)
    GEMINI_GENERATION_MAX_RETRIES: int = Field(default=2, ge=0, le=5)
    GEMINI_GENERATION_RETRY_BASE_SECONDS: float = Field(default=1.0, gt=0.0, le=30.0)
    RAG_ALLOW_GENERAL_KNOWLEDGE_DEFAULT: bool = False

    # Phase 9 — Conversational Chat & Multi-Turn Context
    CHAT_RECENT_MESSAGES_LIMIT: int = Field(default=6, ge=1, le=50)
    CHAT_HISTORY_TOKEN_BUDGET: int = Field(default=1500, ge=200, le=8000)
    CHAT_SUMMARY_TRIGGER_MESSAGES: int = Field(default=8, ge=4, le=100)
    CHAT_MAX_PAGE_SIZE: int = Field(default=50, ge=1, le=200)

    # Phase 6.2 — ChromaDB Vector Store
    CHROMA_PERSIST_DIRECTORY: Path = BACKEND_DIR / "data" / "chroma"
    CHROMA_COLLECTION_NAME: str = "document_chunks_v1"
    CHROMA_UPSERT_BATCH_SIZE: int = Field(default=100, ge=1, le=5000)

    # Phase 6.3 — Vector Synchronization & Recovery
    VECTOR_SYNC_MAX_RETRIES: int = Field(default=5, ge=0, le=20)
    VECTOR_SYNC_RETRY_BASE_SECONDS: float = Field(default=2.0, gt=0.0, le=300.0)
    VECTOR_SYNC_LEASE_SECONDS: int = Field(default=300, ge=10, le=3600)
    VECTOR_SYNC_RECOVERY_BATCH_SIZE: int = Field(default=50, ge=1, le=500)

    # Phase 5.2 — Document Chunking Strategies
    CHUNKING_TARGET_TOKENS: int = Field(default=350, ge=20, le=8192)
    CHUNKING_MAX_TOKENS: int = Field(default=500, ge=20, le=16384)
    CHUNKING_MIN_TOKENS: int = Field(default=50, ge=1, le=4096)
    CHUNKING_OVERLAP_TOKENS: int = Field(default=50, ge=0, le=4096)
    CHUNKING_TABLE_ROW_GROUP_SIZE: int = Field(default=15, ge=1, le=500)
    CHUNKING_EXCEL_ROW_GROUP_SIZE: int = Field(default=20, ge=1, le=500)
    CHUNKING_CSV_ROW_GROUP_SIZE: int = Field(default=25, ge=1, le=500)
    CHUNKING_CHARS_PER_TOKEN: float = Field(default=4.0, gt=0.5, le=10.0)

    # Phase 11 — Excel and CSV Analytical Engine
    ANALYTICS_MAX_FILE_SIZE_BYTES: int = Field(default=26214400, ge=1024, le=104857600)
    ANALYTICS_MAX_ROWS_LOADED: int = Field(default=100000, ge=10, le=1000000)
    ANALYTICS_MAX_COLUMNS: int = Field(default=200, ge=1, le=2000)
    ANALYTICS_MAX_PROCESSING_SECONDS: float = Field(default=15.0, gt=0.5, le=120.0)
    ANALYTICS_MAX_GROUP_COMBINATIONS: int = Field(default=1000, ge=1, le=50000)
    ANALYTICS_MAX_OUTPUT_ROWS: int = Field(default=200, ge=1, le=5000)
    ANALYTICS_MAX_CHART_POINTS: int = Field(default=50, ge=2, le=500)
    ANALYTICS_MAX_SOURCE_ROWS_PER_RESULT: int = Field(default=50, ge=1, le=500)

    # Phase 12 — Redis, Celery & Background Document Processing
    REDIS_URL: str = "redis://localhost:6379/0"
    REDIS_CONNECT_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0.1, le=30.0)
    REDIS_HEALTHCHECK_REQUIRED: bool = False
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"
    CELERY_TASK_ALWAYS_EAGER: bool = False
    CELERY_AUTO_DISPATCH_ON_UPLOAD: bool = True
    CELERY_WORKER_CONCURRENCY: int = Field(default=2, ge=1, le=32)
    CELERY_TASK_SOFT_TIME_LIMIT_SECONDS: int = Field(default=300, ge=30, le=3600)
    CELERY_TASK_TIME_LIMIT_SECONDS: int = Field(default=360, ge=60, le=7200)
    PROCESSING_MAX_ATTEMPTS: int = Field(default=4, ge=1, le=20)
    PROCESSING_RETRY_BASE_SECONDS: float = Field(default=5.0, gt=0.5, le=300.0)
    PROCESSING_LEASE_SECONDS: int = Field(default=420, ge=30, le=7200)

    @field_validator("API_V1_PREFIX")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API prefix starts with a slash and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            raise ValueError("API_V1_PREFIX must start with '/'.")
        return cleaned.rstrip("/") or "/"

    @field_validator("DATABASE_URL")
    @classmethod
    def validate_database_url(cls, value: str) -> str:
        """Ensure DATABASE_URL is a valid PostgreSQL connection string."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("DATABASE_URL must not be empty.")
        parsed = urlparse(cleaned)
        if not parsed.scheme.startswith("postgresql"):
            raise ValueError(
                "DATABASE_URL must use a PostgreSQL scheme (e.g., postgresql+psycopg)."
            )
        if not parsed.hostname or not parsed.path or parsed.path == "/":
            raise ValueError("DATABASE_URL must include a hostname and database name.")
        return cleaned

    @field_validator("JWT_SECRET_KEY")
    @classmethod
    def validate_jwt_secret_key(cls, value: SecretStr) -> SecretStr:
        """Ensure JWT_SECRET_KEY is non-empty and meets minimum length."""
        secret = value.get_secret_value().strip()
        if len(secret) < 16:
            raise ValueError("JWT_SECRET_KEY must be at least 16 characters long.")
        return SecretStr(secret)

    @field_validator("FRONTEND_ORIGINS", mode="before")
    @classmethod
    def parse_frontend_origins(cls, value: Any) -> list[str]:
        """Parse comma-separated origins or list into validated HTTP(S) origin strings."""
        if isinstance(value, str):
            raw_items = [item.strip() for item in value.split(",") if item.strip()]
        elif isinstance(value, list):
            raw_items = [str(item).strip() for item in value if str(item).strip()]
        else:
            raise ValueError(
                "FRONTEND_ORIGINS must be a comma-separated string or list of origins."
            )

        validated: list[str] = []
        for origin in raw_items:
            parsed = urlparse(origin)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                raise ValueError(f"Invalid CORS origin: {origin!r}")
            if parsed.path not in {"", "/"} or parsed.query or parsed.fragment:
                raise ValueError(
                    f"CORS origin must not include path, query, or fragment: {origin!r}"
                )
            validated.append(f"{parsed.scheme}://{parsed.netloc}")
        return validated

    @field_validator("LOG_LEVEL", mode="before")
    @classmethod
    def normalize_log_level(cls, value: Any) -> str:
        """Normalize log level string to uppercase."""
        if isinstance(value, str):
            return value.strip().upper()
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
