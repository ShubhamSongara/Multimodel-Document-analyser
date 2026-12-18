import { ArrowRight, Files, FolderKanban, ShieldCheck, User as UserIcon } from 'lucide-react'
import { Link } from 'react-router-dom'

import { BackendHealthCard } from '@/components/common/BackendHealthCard'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useAuth } from '@/context/AuthContext'
import { useWorkspaces } from '@/context/WorkspaceContext'

export function DashboardPage() {
  const { user } = useAuth()
  const { workspaces, selectedWorkspace, isLoading: isWorkspacesLoading } = useWorkspaces()

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-2">
          <Badge variant="success">Authenticated Session</Badge>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">
            Welcome, {user?.full_name ?? 'User'}
          </h1>
          <p className="text-sm text-muted-foreground">
            Multimodal RAG Based Document Analyser — Workspace &amp; Document Dashboard
          </p>
        </div>

        <Link to="/documents">
          <Button>
            <Files className="h-4 w-4" aria-hidden="true" />
            <span>Open Document Library</span>
            <ArrowRight className="h-4 w-4" aria-hidden="true" />
          </Button>
        </Link>
      </section>

      <div className="grid gap-4 md:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <FolderKanban className="h-4 w-4 text-primary" aria-hidden="true" />
              <span>Active Workspace</span>
            </CardTitle>
            <CardDescription>
              {isWorkspacesLoading
                ? 'Loading your workspaces...'
                : `${workspaces.length} workspace(s) available`}
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
            {selectedWorkspace ? (
              <div className="space-y-1">
                <p className="text-base font-semibold text-foreground">{selectedWorkspace.name}</p>
                <p className="text-sm text-muted-foreground">
                  {selectedWorkspace.description || 'No description provided.'}
                </p>
              </div>
            ) : (
              <p className="text-sm text-muted-foreground">
                No workspace selected. Use the sidebar to create or select a workspace.
              </p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <UserIcon className="h-4 w-4 text-primary" aria-hidden="true" />
              <span>Account Profile</span>
            </CardTitle>
            <CardDescription>Verified from /api/v1/auth/me</CardDescription>
          </CardHeader>
          <CardContent>
            <dl className="space-y-2 text-sm">
              <div className="flex justify-between gap-2 border-b pb-2">
                <dt className="text-muted-foreground">Full name</dt>
                <dd className="font-medium">{user?.full_name}</dd>
              </div>
              <div className="flex justify-between gap-2 border-b pb-2">
                <dt className="text-muted-foreground">Email</dt>
                <dd className="font-medium">{user?.email}</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt className="text-muted-foreground">Status</dt>
                <dd className="flex items-center gap-1 font-medium text-emerald-700">
                  <ShieldCheck className="h-4 w-4" aria-hidden="true" />
                  <span>{user?.is_active ? 'Active' : 'Inactive'}</span>
                </dd>
              </div>
            </dl>
          </CardContent>
        </Card>
      </div>

      <BackendHealthCard />
    </div>
  )
}
