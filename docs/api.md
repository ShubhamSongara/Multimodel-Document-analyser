# API Contracts — Phase 2 (Stage 2.4)

Base URL (local): `http://localhost:8000`  
API Prefix: `/api/v1`

## Error Response Format

All error responses use the centralized envelope from `app/core/exceptions.py`:

```json
{
  "error": {
    "code": "RESOURCE_NOT_FOUND",
    "message": "Workspace not found."
  }
}
```

- `401 Unauthorized` (`AUTHENTICATION_ERROR`) — missing, invalid, or expired Bearer token (`WWW-Authenticate: Bearer`).
- `403 Forbidden` (`AUTHORIZATION_ERROR`) — inactive user or untrusted CSRF origin.
- `404 Not Found` (`RESOURCE_NOT_FOUND`) — resource missing or not owned by the authenticated user.
- `422 Unprocessable Content` (`VALIDATION_ERROR`) — Pydantic validation error with field locations (no raw input echoed).
- `500 Internal Server Error` (`INTERNAL_SERVER_ERROR`) — safe generic message without stack traces.
- `503 Service Unavailable` (`DATABASE_ERROR`) — safe generic message when PostgreSQL is unavailable.

---

## Workspace Endpoints

All workspace endpoints require `Authorization: Bearer <access_token>`.

### 1. Create Workspace
- **Method & Path:** `POST /api/v1/workspaces`
- **Request Body (`WorkspaceCreate`):**
  - `name` (`string`, required, 1–120 chars after trimming, non-whitespace)
  - `description` (`string | null`, optional, max 2000 chars)
- **Response:** `201 Created` → `WorkspaceResponse` (`id`, `name`, `description`, `user_id`, `created_at`, `updated_at`)

### 2. List Workspaces
- **Method & Path:** `GET /api/v1/workspaces`
- **Response:** `200 OK` → `list[WorkspaceResponse]` (filtered by `user_id == current_user.id`, ordered by `updated_at DESC, created_at DESC`)

### 3. Retrieve Workspace
- **Method & Path:** `GET /api/v1/workspaces/{workspace_id}`
- **Path Parameter:** `workspace_id` (`UUID`)
- **Response:** `200 OK` → `WorkspaceResponse`, or `404` if missing/not owned.

### 4. Update Workspace
- **Method & Path:** `PATCH /api/v1/workspaces/{workspace_id}`
- **Path Parameter:** `workspace_id` (`UUID`)
- **Request Body (`WorkspaceUpdate`):** optional `name` (non-empty, non-null if provided), optional `description`
- **Response:** `200 OK` → `WorkspaceResponse`, or `404` if missing/not owned.

### 5. Delete Workspace
- **Method & Path:** `DELETE /api/v1/workspaces/{workspace_id}`
- **Path Parameter:** `workspace_id` (`UUID`)
- **Response:** `204 No Content`, or `404` if missing/not owned. Cascades to `documents`, `document_chunks`, `chats`, and `messages`.

---

## Document Metadata Endpoint

### 6. List Workspace Documents
- **Method & Path:** `GET /api/v1/workspaces/{workspace_id}/documents`
- **Path Parameter:** `workspace_id` (`UUID`)
- **Response:** `200 OK` → `list[DocumentResponse]` (`id`, `workspace_id`, `user_id`, `original_filename`, `stored_filename`, `file_extension`, `mime_type`, `file_size_bytes`, `storage_path`, `checksum`, `status`, `created_at`, `updated_at`), or `404` if workspace is missing/not owned.
