import { apiClient, normalizeApiError } from '@/services/apiClient'
import type { Workspace, WorkspaceCreateRequest } from '@/types/workspace'

/** Fetch all workspaces owned by the authenticated user. */
export async function listWorkspaces(signal?: AbortSignal): Promise<Workspace[]> {
  try {
    const response = await apiClient.get<Workspace[]>('/api/v1/workspaces', { signal })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

/** Create a new workspace for the authenticated user. */
export async function createWorkspace(payload: WorkspaceCreateRequest): Promise<Workspace> {
  try {
    const response = await apiClient.post<Workspace>('/api/v1/workspaces', payload)
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
