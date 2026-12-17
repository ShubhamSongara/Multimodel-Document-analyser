import { ArrowRight, Layers, ShieldCheck, Workflow } from 'lucide-react'
import { Link } from 'react-router-dom'

import { BackendHealthCard } from '@/components/common/BackendHealthCard'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'

export function HomePage() {
  return (
    <div className="space-y-8">
      <section className="space-y-4">
        <Badge variant="secondary">Phase 1.2 Foundation</Badge>
        <div className="space-y-2">
          <h1 className="text-3xl font-bold tracking-tight text-foreground sm:text-4xl">
            Multimodal RAG Based Document Analyser
          </h1>
          <p className="max-w-2xl text-base text-muted-foreground">
            Frontend application foundation built with React, TypeScript, Vite, Tailwind CSS,
            shadcn/ui, React Router, and Axios, connected to the FastAPI backend.
          </p>
        </div>
        <div className="flex flex-wrap gap-3 pt-1">
          <Link to="/status">
            <Button>
              <span>View System Status</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </Button>
          </Link>
        </div>
      </section>

      <BackendHealthCard />

      <section className="grid gap-4 sm:grid-cols-3">
        <Card>
          <CardHeader>
            <Layers className="mb-1 h-5 w-5 text-primary" aria-hidden="true" />
            <CardTitle className="text-base">Modular Architecture</CardTitle>
            <CardDescription>
              Clean separation across routes, layouts, reusable UI components, hooks, and API
              services.
            </CardDescription>
          </CardHeader>
          <CardContent />
        </Card>

        <Card>
          <CardHeader>
            <Workflow className="mb-1 h-5 w-5 text-primary" aria-hidden="true" />
            <CardTitle className="text-base">Centralized API Client</CardTitle>
            <CardDescription>
              Environment-configured Axios instance with structured network and HTTP error
              normalization.
            </CardDescription>
          </CardHeader>
          <CardContent />
        </Card>

        <Card>
          <CardHeader>
            <ShieldCheck className="mb-1 h-5 w-5 text-primary" aria-hidden="true" />
            <CardTitle className="text-base">Ready for Next Stages</CardTitle>
            <CardDescription>
              Prepared for PostgreSQL integration, JWT authentication, and document workspaces in
              upcoming phases.
            </CardDescription>
          </CardHeader>
          <CardContent />
        </Card>
      </section>
    </div>
  )
}
