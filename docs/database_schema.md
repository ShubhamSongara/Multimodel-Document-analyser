# Database Schema — Phase 2.1

**Alembic Revision:** `04033571d09a` (parent: `0002_auth_tables`)

## Models & Tables

### 1. `User` (`users`) — Phase 1.4
- **Fields:** `id` (UUID PK), `full_name` (VARCHAR 120), `email` (VARCHAR 255, unique, indexed, lowercase check), `hashed_password` (VARCHAR 255), `is_active` (BOOLEAN), `is_verified` (BOOLEAN), `created_at`, `updated_at`.
- **Relationships:** `refresh_tokens` (1:N `RefreshToken`), `workspaces` (1:N `Workspace`).

### 2. `RefreshToken` (`refresh_tokens`) — Phase 1.4
- **Fields:** `id` (UUID PK), `user_id` (UUID FK -> `users.id`), `token_hash` (VARCHAR 64, unique, indexed), `token_family_id` (UUID, indexed), `expires_at`, `created_at`, `revoked_at`, `replaced_by_token_id` (UUID FK -> `refresh_tokens.id`).

### 3. `Workspace` (`workspaces`)
- **Fields:** `id` (UUID PK), `user_id` (UUID FK -> `users.id`, indexed), `name` (VARCHAR 120), `description` (TEXT, nullable), `created_at`, `updated_at`.
- **Constraints:** `uq_workspaces_id_user_id` on `(id, user_id)`.
- **Relationships:** `user` (N:1 `User`), `documents` (1:N `Document`), `chats` (1:N `Chat`).

### 4. `Document` (`documents`)
- **Fields:** `id` (UUID PK), `workspace_id` (UUID, indexed), `user_id` (UUID, indexed), `original_filename` (VARCHAR 255), `stored_filename` (VARCHAR 255, nullable), `file_extension` (VARCHAR 32), `mime_type` (VARCHAR 128), `file_size_bytes` (BIGINT), `storage_path` (VARCHAR 512, nullable), `checksum` (VARCHAR 128, nullable), `status` (VARCHAR 32, default `'UPLOADED'`, indexed), `created_at`, `updated_at`.
- **Constraints:**
  - `fk_documents_workspace_owner`: `(workspace_id, user_id)` -> `workspaces(id, user_id)` (`ON DELETE CASCADE`)
  - `uq_documents_id_workspace_user`: `(id, workspace_id, user_id)`
  - `ck_documents_file_size_non_negative`: `file_size_bytes >= 0`
  - `ck_documents_valid_document_status`: `status IN ('UPLOADED', 'VALIDATING', 'PENDING_PROCESSING', 'PROCESSING', 'COMPLETED', 'FAILED')`
- **Relationships:** `workspace` (N:1 `Workspace`), `chunks` (1:N `DocumentChunk`).

### 5. `Chat` (`chats`)
- **Fields:** `id` (UUID PK), `workspace_id` (UUID, indexed), `user_id` (UUID, indexed), `title` (VARCHAR 255, nullable), `created_at`, `updated_at`.
- **Constraints:**
  - `fk_chats_workspace_owner`: `(workspace_id, user_id)` -> `workspaces(id, user_id)` (`ON DELETE CASCADE`)
  - `uq_chats_id_user_id`: `(id, user_id)`
- **Relationships:** `workspace` (N:1 `Workspace`), `messages` (1:N `Message`).

### 6. `Message` (`messages`)
- **Fields:** `id` (UUID PK), `chat_id` (UUID, indexed), `user_id` (UUID, indexed), `role` (VARCHAR 20), `content` (TEXT), `message_metadata` (JSONB/JSON, nullable), `created_at` (indexed).
- **Constraints:**
  - `fk_messages_chat_owner`: `(chat_id, user_id)` -> `chats(id, user_id)` (`ON DELETE CASCADE`)
  - `ck_messages_valid_message_role`: `role IN ('user', 'assistant', 'system')`
- **Relationships:** `chat` (N:1 `Chat`).

### 7. `DocumentChunk` (`document_chunks`)
- **Fields:** `id` (UUID PK), `document_id` (UUID, indexed), `workspace_id` (UUID, indexed), `user_id` (UUID, indexed), `chunk_index` (INTEGER), `content` (TEXT), `chunk_metadata` (JSONB/JSON, nullable), `page_number` (INTEGER, nullable), `sheet_name` (VARCHAR 255, nullable), `row_start` (INTEGER, nullable), `row_end` (INTEGER, nullable), `section_heading` (VARCHAR 512, nullable), `chunk_type` (VARCHAR 64, nullable), `token_count` (INTEGER, nullable), `created_at`.
- **Constraints:**
  - `fk_document_chunks_document_owner`: `(document_id, workspace_id, user_id)` -> `documents(id, workspace_id, user_id)` (`ON DELETE CASCADE`)
  - `uq_document_chunks_document_id_chunk_index`: `(document_id, chunk_index)`
  - `ck_document_chunks_chunk_index_non_negative`: `chunk_index >= 0`
- **Relationships:** `document` (N:1 `Document`).

## Ownership & Cascade Policy
- Composite foreign keys enforce at the database level that a `Document` or `Chat` cannot reference a `Workspace` owned by a different user, a `Message` cannot reference a `Chat` owned by a different user, and a `DocumentChunk` cannot reference a `Document` belonging to a different workspace or user.
- All parent-child links use `ON DELETE CASCADE` (with matching ORM `cascade="all, delete-orphan"`): deleting a `User` deletes their `Workspace`s and `RefreshToken`s; deleting a `Workspace` deletes its `Document`s and `Chat`s; deleting a `Document` deletes its `DocumentChunk`s; deleting a `Chat` deletes its `Message`s.
