import { apiClient, normalizeApiError } from '@/services/apiClient'
import type { DocumentItem } from '@/types/document'

/**
 * Fetch document metadata records for a workspace.
 * Expected backend contract: `GET /api/v1/workspaces/{workspace_id}/documents`.
 */
export async function listWorkspaceDocuments(
  workspaceId: string,
  signal?: AbortSignal,
): Promise<DocumentItem[]> {
  try {
    const response = await apiClient.get<DocumentItem[]>(
      `/api/v1/workspaces/${workspaceId}/documents`,
      { signal },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
