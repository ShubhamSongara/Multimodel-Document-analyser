import { Files, FolderOpen, RefreshCw } from 'lucide-react'

import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { DocumentRow } from '@/components/documents/DocumentRow'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useWorkspaces } from '@/context/WorkspaceContext'
import { useWorkspaceDocuments } from '@/hooks/useWorkspaceDocuments'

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
            Create or select a workspace from the sidebar to view its document library.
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
              title={
                documentsError.status === 404
                  ? 'Document listing endpoint unavailable'
                  : 'Failed to load documents'
              }
              message={
                documentsError.status === 404
                  ? 'The backend document-list endpoint (GET /api/v1/workspaces/{workspace_id}/documents) is not implemented yet. It will be connected in Phase 3.'
                  : documentsError.message
              }
              code={documentsError.code}
              onRetry={refreshDocuments}
            />
          ) : documents.length === 0 ? (
            <div className="rounded-lg border border-dashed bg-muted/20 px-4 py-10 text-center">
              <p className="text-sm font-medium text-foreground">No documents yet</p>
              <p className="mt-1 text-xs text-muted-foreground">
                This workspace has no documents. Document upload will be available in Phase 3.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {documents.map((doc) => (
                <DocumentRow key={doc.id} document={doc} />
              ))}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
