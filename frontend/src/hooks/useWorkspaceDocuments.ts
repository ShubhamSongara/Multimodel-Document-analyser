import { useCallback, useEffect, useState } from 'react'

import { listWorkspaceDocuments } from '@/services/documentService'
import type { ApiError } from '@/types/api'
import type { DocumentItem } from '@/types/document'

interface UseWorkspaceDocumentsResult {
  documents: DocumentItem[]
  isLoading: boolean
  error: ApiError | null
  refresh: () => void
}

/** Load documents for the currently selected workspace. */
export function useWorkspaceDocuments(
  workspaceId: string | null,
): UseWorkspaceDocumentsResult {
  const [documents, setDocuments] = useState<DocumentItem[]>([])
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<ApiError | null>(null)
  const [version, setVersion] = useState(0)

  const refresh = useCallback(() => {
    setVersion((prev) => prev + 1)
  }, [])

  useEffect(() => {
    if (!workspaceId) {
      setDocuments([])
      setError(null)
      setIsLoading(false)
      return
    }

    const controller = new AbortController()

    async function loadDocuments() {
      setIsLoading(true)
      setError(null)
      try {
        const items = await listWorkspaceDocuments(workspaceId as string, controller.signal)
        if (!controller.signal.aborted) {
          setDocuments(items)
        }
      } catch (err) {
        if (controller.signal.aborted) return
        const apiError = err as ApiError
        if (apiError.code !== 'REQUEST_CANCELED') {
          setDocuments([])
          setError(apiError)
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsLoading(false)
        }
      }
    }

    void loadDocuments()
    return () => controller.abort()
  }, [workspaceId, version])

  // Poll every 3s while any document has an active non-terminal processing state.
  useEffect(() => {
    if (!workspaceId) return
    const hasActive = documents.some(
      (doc) =>
        doc.status === 'UPLOADED' ||
        doc.status === 'VALIDATING' ||
        doc.status === 'PENDING_PROCESSING' ||
        doc.status === 'PROCESSING' ||
        doc.processing_status === 'RETRYING',
    )
    if (!hasActive) return

    const timer = window.setInterval(() => {
      setVersion((prev) => prev + 1)
    }, 3000)

    return () => window.clearInterval(timer)
  }, [workspaceId, documents])

  return { documents, isLoading, error, refresh }
}
