"""Reusable ChromaDB metadata filter builders for document, workspace, and user isolation."""

import uuid
from typing import Any


def build_document_filter(document_id: uuid.UUID | str) -> dict[str, Any]:
    """Filter records belonging to a specific document_id."""
    return {"document_id": str(document_id)}


def build_workspace_filter(workspace_id: uuid.UUID | str) -> dict[str, Any]:
    """Filter records belonging to a specific workspace_id."""
    return {"workspace_id": str(workspace_id)}


def build_user_filter(user_id: uuid.UUID | str) -> dict[str, Any]:
    """Filter records belonging to a specific user_id."""
    return {"user_id": str(user_id)}


def build_document_in_workspace_filter(
    document_id: uuid.UUID | str,
    workspace_id: uuid.UUID | str,
) -> dict[str, Any]:
    """Filter records matching both document_id and workspace_id."""
    return {
        "$and": [
            {"document_id": str(document_id)},
            {"workspace_id": str(workspace_id)},
        ]
    }


def build_workspace_for_user_filter(
    workspace_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
) -> dict[str, Any]:
    """Filter records matching both workspace_id and authenticated user_id."""
    return {
        "$and": [
            {"workspace_id": str(workspace_id)},
            {"user_id": str(user_id)},
        ]
    }


def build_metadata_filter(
    *,
    document_id: uuid.UUID | str | None = None,
    workspace_id: uuid.UUID | str | None = None,
    user_id: uuid.UUID | str | None = None,
    chunk_type: str | None = None,
) -> dict[str, Any] | None:
    """Combine any non-None metadata predicates using ChromaDB's $and syntax."""
    clauses: list[dict[str, Any]] = []
    if document_id is not None:
        clauses.append({"document_id": str(document_id)})
    if workspace_id is not None:
        clauses.append({"workspace_id": str(workspace_id)})
    if user_id is not None:
        clauses.append({"user_id": str(user_id)})
    if chunk_type is not None:
        clauses.append({"chunk_type": chunk_type})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def build_retrieval_filter(
    *,
    workspace_id: uuid.UUID | str,
    user_id: uuid.UUID | str,
    document_ids: list[uuid.UUID] | None = None,
    sheet_name: str | None = None,
) -> dict[str, Any]:
    """Build mandatory workspace+user isolation filter with optional document_ids/sheet_name."""
    clauses: list[dict[str, Any]] = [
        {"workspace_id": str(workspace_id)},
        {"user_id": str(user_id)},
    ]
    if document_ids:
        if len(document_ids) == 1:
            clauses.append({"document_id": str(document_ids[0])})
        else:
            clauses.append({"document_id": {"$in": [str(did) for did in document_ids]}})
    if sheet_name is not None and sheet_name.strip():
        clauses.append({"sheet_name": sheet_name.strip()})
    return {"$and": clauses}
