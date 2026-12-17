import { AlertCircle } from 'lucide-react'

import { Button } from '@/components/ui/button'
import { cn } from '@/utils/cn'

interface ErrorMessageProps {
  title?: string
  message: string
  code?: string
  onRetry?: () => void
  className?: string
}

export function ErrorMessage({
  title = 'Something went wrong',
  message,
  code,
  onRetry,
  className,
}: ErrorMessageProps) {
  return (
    <div
      role="alert"
      className={cn(
        'rounded-lg border border-red-200 bg-red-50/70 p-4 text-sm text-red-900',
        className,
      )}
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-600" aria-hidden="true" />
        <div className="flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <p className="font-medium">{title}</p>
            {code ? (
              <span className="rounded bg-red-100 px-1.5 py-0.5 font-mono text-xs text-red-800">
                {code}
              </span>
            ) : null}
          </div>
          <p className="text-red-800">{message}</p>
          {onRetry ? (
            <div className="pt-2">
              <Button variant="outline" size="sm" onClick={onRetry}>
                Retry
              </Button>
            </div>
          ) : null}
        </div>
      </div>
    </div>
  )
}
