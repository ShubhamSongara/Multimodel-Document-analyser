import { apiClient, normalizeApiError } from '@/services/apiClient'
import type { DocumentItem, ReprocessDocumentResponse } from '@/types/document'

/**
 * Fetch document metadata records for a workspace.
 * Backend contract: `GET /api/v1/workspaces/{workspace_id}/documents`.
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

/**
 * Upload a single document using multipart/form-data (`file` field) with real progress tracking.
 * Backend contract: `POST /api/v1/workspaces/{workspace_id}/documents`.
 */
export async function uploadWorkspaceDocument(
  workspaceId: string,
  file: File,
  onProgress?: (percent: number) => void,
  signal?: AbortSignal,
): Promise<DocumentItem> {
  const formData = new FormData()
  formData.append('file', file)

  try {
    const response = await apiClient.post<DocumentItem>(
      `/api/v1/workspaces/${workspaceId}/documents`,
      formData,
      {
        signal,
        headers: {
          // Unset default application/json so the browser sets multipart boundary automatically.
          'Content-Type': undefined,
        },
        onUploadProgress: (event) => {
          if (!onProgress) return
          const total = event.total ?? file.size
          if (total > 0) {
            const percent = Math.min(100, Math.max(0, Math.round((event.loaded * 100) / total)))
            onProgress(percent)
          }
        },
      },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

/**
 * Delete an owned document from secure storage and PostgreSQL.
 * Backend contract: `DELETE /api/v1/documents/{document_id}`.
 */
export async function deleteDocument(documentId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/v1/documents/${documentId}`)
  } catch (error) {
    throw normalizeApiError(error)
  }
}

/**
 * Queue a new background processing/reprocessing job for an owned document.
 * Backend contract: `POST /api/v1/documents/{document_id}/reprocess`.
 */
export async function reprocessDocument(documentId: string): Promise<ReprocessDocumentResponse> {
  try {
    const response = await apiClient.post<ReprocessDocumentResponse>(
      `/api/v1/documents/${documentId}/reprocess`,
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
