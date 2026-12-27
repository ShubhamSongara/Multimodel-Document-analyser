import { Check, Files } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { DocumentItem } from '@/types/document'
import { cn } from '@/utils/cn'

interface DocumentScopeSelectorProps {
  documents: DocumentItem[]
  selectedIds: string[]
  disabled?: boolean
  onChange: (nextIds: string[]) => void
}

export function DocumentScopeSelector({
  documents,
  selectedIds,
  disabled = false,
  onChange,
}: DocumentScopeSelectorProps) {
  const completedDocs = documents.filter((d) => d.status === 'COMPLETED')
  const selectableDocs = completedDocs.length > 0 ? completedDocs : documents

  function toggleDoc(docId: string) {
    if (disabled) return
    if (selectedIds.includes(docId)) {
      onChange(selectedIds.filter((id) => id !== docId))
    } else {
      onChange([...selectedIds, docId])
    }
  }

  return (
    <div className="space-y-2 rounded-md border bg-muted/20 p-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 text-xs font-medium text-foreground">
          <Files className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
          <span>Document Scope:</span>
          <Badge variant="secondary" className="text-[11px]">
            {selectedIds.length === 0
              ? `All eligible (${completedDocs.length})`
              : `${selectedIds.length} selected`}
          </Badge>
        </div>
        {selectedIds.length > 0 ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            className="h-6 px-2 text-xs"
            disabled={disabled}
            onClick={() => onChange([])}
          >
            Use all documents
          </Button>
        ) : null}
      </div>

      {selectableDocs.length === 0 ? (
        <p className="text-xs text-muted-foreground">
          No documents uploaded in this workspace yet.
        </p>
      ) : (
        <div className="flex flex-wrap gap-1.5">
          {selectableDocs.map((doc) => {
            const isSelected = selectedIds.includes(doc.id)
            const isReady = doc.status === 'COMPLETED'
            return (
              <button
                key={doc.id}
                type="button"
                disabled={disabled}
                onClick={() => toggleDoc(doc.id)}
                title={isReady ? doc.original_filename : `${doc.original_filename} (${doc.status})`}
                className={cn(
                  'inline-flex items-center gap-1 rounded-md border px-2 py-1 text-xs transition-colors',
                  isSelected
                    ? 'border-primary bg-primary/10 text-foreground font-medium'
                    : 'bg-background text-muted-foreground hover:bg-accent hover:text-foreground',
                  !isReady && 'opacity-65',
                )}
              >
                {isSelected ? <Check className="h-3 w-3 text-primary" aria-hidden="true" /> : null}
                <span className="max-w-[180px] truncate">{doc.original_filename}</span>
                {!isReady ? (
                  <span className="text-[10px] uppercase">({doc.status})</span>
                ) : null}
              </button>
            )
          })}
        </div>
      )}
    </div>
  )
}
