"""Repository for durable VectorSyncOperation outbox persistence and locking."""

import uuid
from datetime import timedelta

from sqlalchemy import and_, or_, select, update
from sqlalchemy.orm import Session

from app.core.security import utc_now
from app.models.vector_sync_operation import VectorSyncOperation
from app.vector_store.sync_status import SyncErrorCategory, SyncOperationStatus, SyncOperationType


class VectorSyncRepository:
    """Encapsulates SQLAlchemy queries, atomic claims, and state updates for sync operations."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def create_operation(
        self,
        *,
        document_id: uuid.UUID | None,
        workspace_id: uuid.UUID,
        user_id: uuid.UUID,
        operation_type: SyncOperationType,
        processing_generation: int,
        expected_chunk_ids: list[str] | None = None,
        stale_chunk_ids: list[str] | None = None,
        max_retries: int = 5,
    ) -> VectorSyncOperation:
        """Persist a new pending VectorSyncOperation in the current transaction."""
        op = VectorSyncOperation(
            document_id=document_id,
            workspace_id=workspace_id,
            user_id=user_id,
            operation_type=operation_type.value,
            processing_generation=processing_generation,
            expected_chunk_ids=expected_chunk_ids,
            stale_chunk_ids=stale_chunk_ids,
            operation_status=SyncOperationStatus.PENDING.value,
            retry_count=0,
            max_retries=max_retries,
        )
        self._db.add(op)
        self._db.flush()
        return op

    def get_by_id(self, operation_id: uuid.UUID) -> VectorSyncOperation | None:
        """Fetch a single synchronization operation by ID."""
        stmt = select(VectorSyncOperation).where(VectorSyncOperation.id == operation_id)
        return self._db.scalar(stmt)

    def list_by_document(self, document_id: uuid.UUID) -> list[VectorSyncOperation]:
        """Return all synchronization operations for a document, newest first."""
        stmt = (
            select(VectorSyncOperation)
            .where(VectorSyncOperation.document_id == document_id)
            .order_by(VectorSyncOperation.created_at.desc())
        )
        return list(self._db.scalars(stmt).all())

    def claim_operation(
        self,
        operation_id: uuid.UUID,
        *,
        lease_seconds: int,
    ) -> VectorSyncOperation | None:
        """Atomically claim an eligible or stale-locked operation for processing."""
        now = utc_now()
        lease_until = now + timedelta(seconds=lease_seconds)

        eligible = or_(
            VectorSyncOperation.operation_status.in_(
                [
                    SyncOperationStatus.PENDING.value,
                    SyncOperationStatus.PARTIAL.value,
                    SyncOperationStatus.FAILED.value,
                ]
            ),
            and_(
                VectorSyncOperation.operation_status == SyncOperationStatus.PROCESSING.value,
                or_(
                    VectorSyncOperation.locked_until.is_(None),
                    VectorSyncOperation.locked_until < now,
                ),
            ),
        )
        stmt = (
            update(VectorSyncOperation)
            .where(VectorSyncOperation.id == operation_id, eligible)
            .values(
                operation_status=SyncOperationStatus.PROCESSING.value,
                locked_until=lease_until,
                updated_at=now,
            )
        )
        result = self._db.execute(stmt)
        self._db.flush()
        if result.rowcount != 1:
            return None
        self._db.expire_all()
        return self.get_by_id(operation_id)

    def list_recoverable_operations(self, *, limit: int = 50) -> list[VectorSyncOperation]:
        """Find pending, retryable-failed, partial, or stale-locked operations."""
        now = utc_now()
        stmt = (
            select(VectorSyncOperation)
            .where(
                or_(
                    VectorSyncOperation.operation_status == SyncOperationStatus.PENDING.value,
                    and_(
                        VectorSyncOperation.operation_status.in_(
                            [
                                SyncOperationStatus.PARTIAL.value,
                                SyncOperationStatus.FAILED.value,
                            ]
                        ),
                        VectorSyncOperation.retry_count < VectorSyncOperation.max_retries,
                        or_(
                            VectorSyncOperation.next_retry_at.is_(None),
                            VectorSyncOperation.next_retry_at <= now,
                        ),
                    ),
                    and_(
                        VectorSyncOperation.operation_status
                        == SyncOperationStatus.PROCESSING.value,
                        VectorSyncOperation.locked_until.is_not(None),
                        VectorSyncOperation.locked_until < now,
                    ),
                )
            )
            .order_by(VectorSyncOperation.created_at.asc())
            .limit(limit)
        )
        return list(self._db.scalars(stmt).all())

    def mark_completed(self, op: VectorSyncOperation) -> VectorSyncOperation:
        """Mark an outbox operation completed and release its lease."""
        now = utc_now()
        op.operation_status = SyncOperationStatus.COMPLETED.value
        op.locked_until = None
        op.next_retry_at = None
        op.completed_at = now
        op.updated_at = now
        self._db.flush()
        return op

    def mark_failure(
        self,
        op: VectorSyncOperation,
        *,
        status: SyncOperationStatus,
        error_category: SyncErrorCategory,
        error_message: str,
        next_retry_at=None,
    ) -> VectorSyncOperation:
        """Record a partial, transient-failed, or permanent-failed operation state."""
        now = utc_now()
        op.operation_status = status.value
        op.retry_count += 1
        op.last_error_category = error_category.value
        op.last_error_message = error_message[:512]
        op.locked_until = None
        op.next_retry_at = next_retry_at
        op.updated_at = now
        self._db.flush()
        return op
