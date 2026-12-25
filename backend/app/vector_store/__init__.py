"""Phase 6.2 ChromaDB storage and Phase 6.3 consistency, recovery, and reconciliation."""

from app.vector_store.client import ChromaClientManager
from app.vector_store.filters import (
    build_document_filter,
    build_document_in_workspace_filter,
    build_metadata_filter,
    build_retrieval_filter,
    build_user_filter,
    build_workspace_filter,
    build_workspace_for_user_filter,
)
from app.vector_store.metadata import build_vector_record, validate_chroma_metadata_dict
from app.vector_store.reconciliation import ReconciliationReport, VectorReconciliationService
from app.vector_store.schemas import (
    StoredVectorRecord,
    VectorDeleteResult,
    VectorRecord,
    VectorStoreConfig,
    VectorUpsertResult,
)
from app.vector_store.service import ChromaVectorStoreService
from app.vector_store.sync_service import VectorSyncResult, VectorSyncService
from app.vector_store.sync_status import (
    SyncErrorCategory,
    SyncOperationStatus,
    SyncOperationType,
    VectorSyncStatus,
)

__all__ = [
    "ChromaClientManager",
    "ChromaVectorStoreService",
    "ReconciliationReport",
    "StoredVectorRecord",
    "SyncErrorCategory",
    "SyncOperationStatus",
    "SyncOperationType",
    "VectorDeleteResult",
    "VectorReconciliationService",
    "VectorRecord",
    "VectorStoreConfig",
    "VectorSyncResult",
    "VectorSyncService",
    "VectorSyncStatus",
    "VectorUpsertResult",
    "build_document_filter",
    "build_document_in_workspace_filter",
    "build_metadata_filter",
    "build_retrieval_filter",
    "build_user_filter",
    "build_vector_record",
    "build_workspace_filter",
    "build_workspace_for_user_filter",
    "validate_chroma_metadata_dict",
]
