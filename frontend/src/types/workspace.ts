/** Workspace record returned by Stage 2.2 `/api/v1/workspaces` endpoints. */
export interface Workspace {
  id: string
  name: string
  description: string | null
  user_id: string
  created_at: string
  updated_at: string
}

/** Request payload for `POST /api/v1/workspaces`. */
export interface WorkspaceCreateRequest {
  name: string
  description?: string | null
}
