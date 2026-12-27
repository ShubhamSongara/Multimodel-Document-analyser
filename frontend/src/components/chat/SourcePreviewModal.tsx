import { X } from 'lucide-react'

import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { DocumentSourcePreview } from '@/types/chat'

interface SourcePreviewModalProps {
  isOpen: boolean
  isLoading: boolean
  error: string | null
  preview: DocumentSourcePreview | null
  onClose: () => void
}

export function SourcePreviewModal({
  isOpen,
  isLoading,
  error,
  preview,
  onClose,
}: SourcePreviewModalProps) {
  if (!isOpen) return null

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/50 p-4"
      role="dialog"
      aria-modal="true"
      aria-label="Source preview"
    >
      <div className="flex max-h-[80vh] w-full max-w-2xl flex-col rounded-lg border bg-card shadow-lg">
        <div className="flex items-center justify-between border-b px-4 py-3">
          <div className="min-w-0">
            <h3 className="truncate text-sm font-semibold text-foreground">
              {preview?.document_name ?? 'Source Preview'}
            </h3>
            {preview ? (
              <div className="mt-1 flex flex-wrap gap-1.5">
                {preview.page_number !== null ? (
                  <Badge variant="outline">Page {preview.page_number}</Badge>
                ) : null}
                {preview.sheet_name !== null ? (
                  <Badge variant="outline">Sheet: {preview.sheet_name}</Badge>
                ) : null}
                {preview.row_start !== null || preview.row_end !== null ? (
                  <Badge variant="outline">
                    Rows {preview.row_start ?? '?'}-{preview.row_end ?? '?'}
                  </Badge>
                ) : null}
                {preview.section_heading !== null ? (
                  <Badge variant="secondary">{preview.section_heading}</Badge>
                ) : null}
              </div>
            ) : null}
          </div>
          <Button
            type="button"
            variant="ghost"
            size="icon"
            onClick={onClose}
            aria-label="Close source preview"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {isLoading ? (
            <div className="flex justify-center py-8">
              <LoadingSpinner label="Loading canonical source..." />
            </div>
          ) : error ? (
            <ErrorMessage message={error} />
          ) : preview ? (
            <pre className="whitespace-pre-wrap rounded-md border bg-muted/40 p-3 font-sans text-sm leading-relaxed text-foreground">
              {preview.content}
            </pre>
          ) : null}
        </div>
      </div>
    </div>
  )
}
