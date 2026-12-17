import { Server } from 'lucide-react'
import { Link } from 'react-router-dom'

import { BackendHealthCard } from '@/components/common/BackendHealthCard'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { getApiBaseUrl } from '@/services/apiClient'

export function SystemStatusPage() {
  const apiBaseUrl = getApiBaseUrl()

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-2xl font-bold tracking-tight">System Status</h1>
          <p className="text-sm text-muted-foreground">
            Verify frontend environment configuration and FastAPI backend reachability.
          </p>
        </div>
        <Link to="/">
          <Button variant="outline" size="sm">
            Back to Overview
          </Button>
        </Link>
      </div>

      <BackendHealthCard />

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2 text-base">
            <Server className="h-4 w-4 text-primary" aria-hidden="true" />
            <span>Frontend Configuration</span>
          </CardTitle>
          <CardDescription>Values loaded from Vite environment variables.</CardDescription>
        </CardHeader>
        <CardContent>
          <dl className="grid gap-3 text-sm sm:grid-cols-2">
            <div className="rounded-lg border p-3">
              <dt className="text-xs font-medium text-muted-foreground">VITE_API_BASE_URL</dt>
              <dd className="mt-1 font-mono text-xs text-foreground">{apiBaseUrl}</dd>
            </div>
            <div className="rounded-lg border p-3">
              <dt className="text-xs font-medium text-muted-foreground">Health Endpoint</dt>
              <dd className="mt-1 font-mono text-xs text-foreground">GET /health</dd>
            </div>
          </dl>
        </CardContent>
      </Card>
    </div>
  )
}
