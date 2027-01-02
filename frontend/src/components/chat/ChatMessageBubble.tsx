import { AlertTriangle, Bot, User as UserIcon } from 'lucide-react'

import { AnalyticalChartCard } from '@/components/chat/AnalyticalChartCard'
import { CitationCard } from '@/components/chat/CitationCard'
import { Badge } from '@/components/ui/badge'
import type {
  AnalyticsMetadata,
  ChartSpecification,
  CitationItem,
  MessageItem,
} from '@/types/chat'
import { cn } from '@/utils/cn'

interface ChatMessageBubbleProps {
  message: MessageItem
  onOpenPreview: (citation: CitationItem) => void
}

function renderSafeFormattedText(content: string) {
  // Split fenced code blocks safely without dangerouslySetInnerHTML
  const segments = content.split(/(```[\s\S]*?```)/g)
  return segments.map((segment, index) => {
    if (segment.startsWith('```') && segment.endsWith('```')) {
      const code = segment.replace(/^```[^\n]*\n?/, '').replace(/```$/, '')
      return (
        <pre
          key={index}
          className="my-2 overflow-x-auto rounded-md border bg-muted p-3 font-mono text-xs text-foreground"
        >
          <code>{code}</code>
        </pre>
      )
    }

    const lines = segment.split('\n')
    return (
      <div key={index} className="space-y-1.5">
        {lines.map((line, lineIdx) => {
          const trimmed = line.trim()
          if (!trimmed) return null
          if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
            return (
              <div key={lineIdx} className="flex gap-2 pl-2">
                <span aria-hidden="true">•</span>
                <span>{trimmed.slice(2)}</span>
              </div>
            )
          }
          return (
            <p key={lineIdx} className="leading-relaxed">
              {line}
            </p>
          )
        })}
      </div>
    )
  })
}

export function ChatMessageBubble({ message, onOpenPreview }: ChatMessageBubbleProps) {
  const isUser = message.role === 'user'

  return (
    <div className={cn('flex gap-3', isUser ? 'justify-end' : 'justify-start')}>
      {!isUser ? (
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full border bg-secondary text-foreground">
          <Bot className="h-4 w-4" aria-hidden="true" />
        </div>
      ) : null}

      <div
        className={cn(
          'max-w-3xl space-y-2.5 rounded-lg px-4 py-3 text-sm',
          isUser
            ? 'bg-primary text-primary-foreground'
            : 'w-full border bg-card text-foreground shadow-xs',
        )}
      >
        {!isUser && message.answer_status ? (
          <div className="flex flex-wrap items-center gap-2">
            <Badge
              variant={
                message.answer_status === 'SUPPORTED'
                  ? 'secondary'
                  : message.answer_status === 'INSUFFICIENT_EVIDENCE'
                    ? 'outline'
                    : 'destructive'
              }
              className="text-[11px]"
            >
              {message.answer_status.replaceAll('_', ' ')}
            </Badge>
            {message.warnings.length > 0 ? (
              <span className="inline-flex items-center gap-1 text-xs text-amber-600 dark:text-amber-400">
                <AlertTriangle className="h-3.5 w-3.5" aria-hidden="true" />
                {message.warnings[0]}
              </span>
            ) : null}
          </div>
        ) : null}

        <div className="space-y-1">{renderSafeFormattedText(message.content)}</div>

        {!isUser && (message.metadata?.analytics || message.metadata?.chart_spec) ? (
          <AnalyticalChartCard
            analytics={message.metadata.analytics as AnalyticsMetadata | undefined}
            chartSpec={message.metadata.chart_spec as ChartSpecification | undefined}
          />
        ) : null}

        {!isUser && message.citations.length > 0 ? (
          <div className="space-y-2 border-t pt-2.5">
            <p className="text-xs font-medium text-muted-foreground">
              Sources ({message.citations.length})
            </p>
            <div className="space-y-2">
              {message.citations.map((citation) => (
                <CitationCard
                  key={citation.citation_id}
                  citation={citation}
                  onOpenPreview={onOpenPreview}
                />
              ))}
            </div>
          </div>
        ) : null}
      </div>

      {isUser ? (
        <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-primary/15 text-primary">
          <UserIcon className="h-4 w-4" aria-hidden="true" />
        </div>
      ) : null}
    </div>
  )
}
