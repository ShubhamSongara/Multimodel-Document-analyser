"""Controlled document upload and processing status lifecycle."""

from enum import StrEnum


class DocumentStatus(StrEnum):
    """Document lifecycle statuses aligned with the project roadmap and DB constraint."""

    UPLOADED = "UPLOADED"
    VALIDATING = "VALIDATING"
    PENDING_PROCESSING = "PENDING_PROCESSING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


ALLOWED_STATUS_TRANSITIONS: dict[DocumentStatus, frozenset[DocumentStatus]] = {
    DocumentStatus.UPLOADED: frozenset({DocumentStatus.VALIDATING, DocumentStatus.FAILED}),
    DocumentStatus.VALIDATING: frozenset(
        {DocumentStatus.PENDING_PROCESSING, DocumentStatus.FAILED}
    ),
    DocumentStatus.PENDING_PROCESSING: frozenset(
        {DocumentStatus.PROCESSING, DocumentStatus.FAILED}
    ),
    DocumentStatus.PROCESSING: frozenset({DocumentStatus.COMPLETED, DocumentStatus.FAILED}),
    DocumentStatus.COMPLETED: frozenset(),
    DocumentStatus.FAILED: frozenset(),
}


def validate_status_transition(
    current: str | DocumentStatus,
    target: str | DocumentStatus,
) -> DocumentStatus:
    """Validate and return the target DocumentStatus, or raise ValueError if disallowed."""
    current_status = DocumentStatus(current)
    target_status = DocumentStatus(target)
    allowed = ALLOWED_STATUS_TRANSITIONS[current_status]
    if target_status not in allowed:
        raise ValueError(
            f"Invalid document status transition from {current_status} to {target_status}."
        )
    return target_status
