"""Vector synchronization statuses and durable outbox operation states (Phase 6.3)."""

from enum import StrEnum


class VectorSyncStatus(StrEnum):
    """Document-level vector synchronization state (separate from extraction DocumentStatus)."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    SYNCED = "SYNCED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    DELETE_PENDING = "DELETE_PENDING"


class SyncOperationType(StrEnum):
    """Types of durable ChromaDB synchronization operations."""

    INDEX = "INDEX"
    DELETE_DOCUMENT = "DELETE_DOCUMENT"
    DELETE_WORKSPACE = "DELETE_WORKSPACE"


class SyncOperationStatus(StrEnum):
    """Lifecycle states of a VectorSyncOperation outbox record."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    PERMANENT_FAILED = "PERMANENT_FAILED"
    COMPLETED = "COMPLETED"


class SyncErrorCategory(StrEnum):
    """Classification of synchronization errors for retry decisions."""

    TRANSIENT = "TRANSIENT"
    PERMANENT = "PERMANENT"
    PARTIAL = "PARTIAL"
    STALE_TIMEOUT = "STALE_TIMEOUT"
