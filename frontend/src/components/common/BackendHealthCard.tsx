import { Activity, RefreshCw } from 'lucide-react'

import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useBackendHealth } from '@/hooks/useBackendHealth'
import { getApiBaseUrl } from '@/services/apiClient'

export function BackendHealthCard() {
  const { state, data, error, refresh } = useBackendHealth()
  const apiBaseUrl = getApiBaseUrl()

  return (
    <Card>
      <CardHeader className="flex flex-row items-start justify-between gap-4">
        <div className="space-y-1">
          <CardTitle className="flex items-center gap-2">
            <Activity className="h-4 w-4 text-primary" aria-hidden="true" />
            <span>Backend Connectivity</span>
          </CardTitle>
          <CardDescription>
            Live health check against <code className="font-mono text-xs">{apiBaseUrl}/health</code>
          </CardDescription>
        </div>

        <Button
          variant="outline"
          size="sm"
          onClick={refresh}
          disabled={state === 'loading'}
        >
          <RefreshCw
            className={`h-3.5 w-3.5 ${state === 'loading' ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          <span>Recheck</span>
        </Button>
      </CardHeader>

      <CardContent className="space-y-4">
        {state === 'loading' ? (
          <LoadingSpinner label="Checking FastAPI backend health..." />
        ) : null}

        {state === 'connected' && data ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border bg-muted/40 p-4">
            <div className="space-y-0.5">
              <p className="text-sm font-medium text-foreground">FastAPI Backend Reachable</p>
              <p className="text-xs text-muted-foreground">
                Response status: <code className="font-mono">{data.status}</code>
              </p>
            </div>
            <Badge variant="success">Connected</Badge>
          </div>
        ) : null}

        {state === 'error' && error ? (
          <ErrorMessage
            title="Backend Unavailable"
            message={error.message}
            code={error.code}
            onRetry={refresh}
          />
        ) : null}
      </CardContent>
    </Card>
  )
}
