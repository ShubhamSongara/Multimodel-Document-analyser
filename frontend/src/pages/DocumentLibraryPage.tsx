import { useState } from 'react'
import { CheckCircle2, Files, FolderOpen, RefreshCw } from 'lucide-react'

import { ConfirmDialog } from '@/components/common/ConfirmDialog'
import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { DocumentRow } from '@/components/documents/DocumentRow'
import { DocumentUploadPanel } from '@/components/documents/DocumentUploadPanel'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useWorkspaces } from '@/context/WorkspaceContext'
import { useWorkspaceDocuments } from '@/hooks/useWorkspaceDocuments'
import { deleteDocument, reprocessDocument } from '@/services/documentService'
import type { ApiError } from '@/types/api'
import type { DocumentItem } from '@/types/document'

export function DocumentLibraryPage() {
  const {
    selectedWorkspace,
    selectedWorkspaceId,
    isLoading: isWorkspacesLoading,
    error: workspaceError,
    refreshWorkspaces,
  } = useWorkspaces()

  const {
    documents,
    isLoading: isDocumentsLoading,
    error: documentsError,
    refresh: refreshDocuments,
  } = useWorkspaceDocuments(selectedWorkspaceId)

  const [pendingDelete, setPendingDelete] = useState<DocumentItem | null>(null)
  const [isDeleting, setIsDeleting] = useState(false)
  const [reprocessingId, setReprocessingId] = useState<string | null>(null)
  const [deleteError, setDeleteError] = useState<ApiError | null>(null)
  const [deleteSuccess, setDeleteSuccess] = useState<string | null>(null)

  async function handleReprocess(target: DocumentItem) {
    if (reprocessingId) return
    setReprocessingId(target.id)
    setDeleteError(null)
    setDeleteSuccess(null)
    try {
      await reprocessDocument(target.id)
      setDeleteSuccess(`Queued reprocessing for "${target.original_filename}".`)
      refreshDocuments()
    } catch (err) {
      setDeleteError(err as ApiError)
    } finally {
      setReprocessingId(null)
    }
  }

  async function handleConfirmDelete() {
    if (!pendingDelete || isDeleting) return

    setIsDeleting(true)
    setDeleteError(null)
    setDeleteSuccess(null)

    try {
      await deleteDocument(pendingDelete.id)
      const deletedName = pendingDelete.original_filename
      setPendingDelete(null)
      setDeleteSuccess(`Deleted "${deletedName}".`)
      refreshDocuments()
    } catch (err) {
      setDeleteError(err as ApiError)
      setPendingDelete(null)
    } finally {
      setIsDeleting(false)
    }
  }

  if (isWorkspacesLoading) {
    return (
      <div className="flex min-h-[40vh] items-center justify-center">
        <LoadingSpinner label="Loading workspaces..." />
      </div>
    )
  }

  if (workspaceError) {
    return (
      <ErrorMessage
        title="Unable to load workspaces"
        message={workspaceError.message}
        code={workspaceError.code}
        onRetry={refreshWorkspaces}
      />
    )
  }

  if (!selectedWorkspace) {
    return (
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-lg">
            <FolderOpen className="h-5 w-5 text-primary" aria-hidden="true" />
            <span>No Workspace Selected</span>
          </CardTitle>
          <CardDescription>
            Create or select a workspace from the sidebar to upload and view documents.
          </CardDescription>
        </CardHeader>
      </Card>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight text-foreground">
            {selectedWorkspace.name}
          </h1>
          <p className="text-sm text-muted-foreground">
            {selectedWorkspace.description || 'Document library for the selected workspace.'}
          </p>
        </div>

        <Button
          variant="outline"
          size="sm"
          onClick={refreshDocuments}
          disabled={isDocumentsLoading}
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${isDocumentsLoading ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          <span>Refresh</span>
        </Button>
      </div>

      <DocumentUploadPanel
        workspaceId={selectedWorkspace.id}
        workspaceName={selectedWorkspace.name}
        onUploadSuccess={() => {
          setDeleteSuccess(null)
          setDeleteError(null)
          refreshDocuments()
        }}
      />

      {deleteSuccess ? (
        <div
          role="status"
          className="flex items-center gap-2 rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-800"
        >
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" aria-hidden="true" />
          <span>{deleteSuccess}</span>
        </div>
      ) : null}

      {deleteError ? (
        <ErrorMessage
          title="Failed to delete document"
          message={deleteError.message}
          code={deleteError.code}
        />
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Files className="h-4 w-4 text-primary" aria-hidden="true" />
            <span>Documents</span>
          </CardTitle>
          <CardDescription>
            Uploaded files and processing status for {selectedWorkspace.name}.
          </CardDescription>
        </CardHeader>
        <CardContent>
          {isDocumentsLoading ? (
            <div className="py-8">
              <LoadingSpinner label="Loading documents..." />
            </div>
          ) : documentsError ? (
            <ErrorMessage
              title="Failed to load documents"
              message={documentsError.message}
              code={documentsError.code}
              onRetry={refreshDocuments}
            />
          ) : documents.length === 0 ? (
            <div className="rounded-lg border border-dashed bg-muted/20 px-4 py-10 text-center">
              <p className="text-sm font-medium text-foreground">No documents yet</p>
              <p className="mt-1 text-xs text-muted-foreground">
                Upload a supported document above to add it to {selectedWorkspace.name}.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {documents.map((doc) => (
                <DocumentRow
                  key={doc.id}
                  document={doc}
                  isDeleting={isDeleting && pendingDelete?.id === doc.id}
                  isReprocessing={reprocessingId === doc.id}
                  onReprocess={(target) => void handleReprocess(target)}
                  onDelete={(target) => {
                    setDeleteError(null)
                    setDeleteSuccess(null)
                    setPendingDelete(target)
                  }}
                />
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <ConfirmDialog
        open={Boolean(pendingDelete)}
        title="Delete document?"
        description={
          pendingDelete
            ? `Are you sure you want to permanently delete "${pendingDelete.original_filename}"? This removes both the stored file and its metadata.`
            : ''
        }
        confirmLabel="Delete document"
        isLoading={isDeleting}
        onConfirm={() => void handleConfirmDelete()}
        onCancel={() => {
          if (!isDeleting) {
            setPendingDelete(null)
          }
        }}
      />
    </div>
  )
}
