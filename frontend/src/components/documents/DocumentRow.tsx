import { FileText, RotateCcw, Trash2 } from 'lucide-react'

import { DocumentStatusBadge } from '@/components/documents/DocumentStatusBadge'
import { Button } from '@/components/ui/button'
import type { DocumentItem } from '@/types/document'
import { formatBytes } from '@/utils/uploadPolicy'

function formatDate(isoString: string): string {
  const parsed = new Date(isoString)
  if (Number.isNaN(parsed.getTime())) return '—'
  return parsed.toLocaleDateString(undefined, {
    year: 'numeric',
    month: 'short',
    day: 'numeric',
  })
}

interface DocumentRowProps {
  document: DocumentItem
  onDelete?: (document: DocumentItem) => void
  onReprocess?: (document: DocumentItem) => void
  isDeleting?: boolean
  isReprocessing?: boolean
}

export function DocumentRow({
  document,
  onDelete,
  onReprocess,
  isDeleting = false,
  isReprocessing = false,
}: DocumentRowProps) {
  const ext = document.file_extension?.trim().toUpperCase() || 'FILE'
  const progress = document.progress_percentage ?? null
  const stage = document.processing_stage
  const isProcessing =
    document.status === 'PROCESSING' || document.processing_status === 'RETRYING'
  const canReprocess =
    Boolean(onReprocess) &&
    (document.status === 'FAILED' || document.status === 'COMPLETED')

  return (
    <article className="flex flex-col justify-between gap-3 rounded-lg border bg-card p-4 transition-colors hover:bg-muted/20 sm:flex-row sm:items-center">
      <div className="flex min-w-0 items-start gap-3">
        <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-secondary text-secondary-foreground">
          <FileText className="h-5 w-5" aria-hidden="true" />
        </div>
        <div className="min-w-0 space-y-1">
          <p className="truncate text-sm font-medium text-foreground">
            {document.original_filename}
          </p>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[11px] font-medium text-foreground">
              {ext}
            </span>
            <span>{formatBytes(document.file_size_bytes)}</span>
            <span>Added {formatDate(document.created_at)}</span>
          </div>
          {isProcessing && progress !== null ? (
            <div className="space-y-1 pt-1">
              <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                <span>{stage ? stage.toLowerCase().replaceAll('_', ' ') : 'processing'}</span>
                <span>{progress}%</span>
              </div>
              <div className="h-1.5 w-48 overflow-hidden rounded-full bg-muted">
                <div
                  className="h-full bg-primary transition-all"
                  style={{ width: `${Math.min(100, Math.max(0, progress))}%` }}
                />
              </div>
            </div>
          ) : null}
          {document.status === 'FAILED' ? (
            <p className="text-xs text-red-600">
              {document.processing_error ||
                'Document processing failed. Review file format or retry processing.'}
            </p>
          ) : null}
        </div>
      </div>

      <div className="flex shrink-0 items-center justify-end gap-2">
        <DocumentStatusBadge
          status={document.status}
          processingStatus={document.processing_status}
        />
        {canReprocess && onReprocess ? (
          <Button
            type="button"
            variant="outline"
            size="sm"
            onClick={() => onReprocess(document)}
            disabled={isReprocessing || isDeleting}
            aria-label={
              document.status === 'FAILED'
                ? `Retry ${document.original_filename}`
                : `Reprocess ${document.original_filename}`
            }
          >
            <RotateCcw className="mr-1 h-3.5 w-3.5" aria-hidden="true" />
            {document.status === 'FAILED' ? 'Retry' : 'Reprocess'}
          </Button>
        ) : null}
        {onDelete ? (
          <Button
            type="button"
            variant="ghost"
            size="icon"
            onClick={() => onDelete(document)}
            disabled={isDeleting}
            aria-label={`Delete ${document.original_filename}`}
          >
            <Trash2 className="h-4 w-4 text-muted-foreground hover:text-red-600" aria-hidden="true" />
          </Button>
        ) : null}
      </div>
    </article>
  )
}
