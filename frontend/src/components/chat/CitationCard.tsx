import { ExternalLink, FileText } from 'lucide-react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import type { CitationItem } from '@/types/chat'

interface CitationCardProps {
  citation: CitationItem
  onOpenPreview: (citation: CitationItem) => void
}

export function CitationCard({ citation, onOpenPreview }: CitationCardProps) {
  const locationTags: string[] = []
  if (citation.page_number !== null) {
    locationTags.push(`Page ${citation.page_number}`)
  }
  if (citation.sheet_name !== null) {
    locationTags.push(`Sheet: ${citation.sheet_name}`)
  }
  if (citation.row_start !== null || citation.row_end !== null) {
    const start = citation.row_start ?? '?'
    const end = citation.row_end ?? '?'
    locationTags.push(`Rows ${start}-${end}`)
  }
  if (citation.section_heading !== null) {
    locationTags.push(citation.section_heading)
  }

  return (
    <div className="rounded-md border bg-background/80 p-2.5 text-xs space-y-1.5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <Badge variant="secondary" className="font-mono text-[11px]">
            {citation.citation_id}
          </Badge>
          <span className="inline-flex items-center gap-1 font-medium text-foreground">
            <FileText className="h-3.5 w-3.5 text-muted-foreground" aria-hidden="true" />
            {citation.document_name}
          </span>
          {locationTags.map((tag) => (
            <Badge key={tag} variant="outline" className="text-[11px]">
              {tag}
            </Badge>
          ))}
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 px-2 text-xs"
          onClick={() => onOpenPreview(citation)}
        >
          <ExternalLink className="mr-1 h-3 w-3" aria-hidden="true" />
          View source
        </Button>
      </div>
      <blockquote className="border-l-2 border-primary/40 pl-2.5 text-muted-foreground italic">
        “{citation.supporting_quote}”
        {citation.is_excerpt ? (
          <span className="ml-1 not-italic text-[10px] text-muted-foreground">(excerpt)</span>
        ) : null}
      </blockquote>
    </div>
  )
}
