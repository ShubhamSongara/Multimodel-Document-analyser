import { FileText, Trash2 } from 'lucide-react'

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
  isDeleting?: boolean
}

export function DocumentRow({ document, onDelete, isDeleting = false }: DocumentRowProps) {
  const ext = document.file_extension?.trim().toUpperCase() || 'FILE'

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
          {document.status === 'FAILED' ? (
            <p className="text-xs text-red-600">
              Document processing failed. Review file format or delete and re-upload.
            </p>
          ) : null}
        </div>
      </div>

      <div className="flex shrink-0 items-center justify-end gap-2">
        <DocumentStatusBadge status={document.status} />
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
