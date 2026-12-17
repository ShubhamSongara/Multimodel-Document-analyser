import { useState } from 'react'
import { FileText, LogOut, ShieldCheck, User as UserIcon } from 'lucide-react'
import { useNavigate } from 'react-router-dom'

import { BackendHealthCard } from '@/components/common/BackendHealthCard'
import { ErrorMessage } from '@/components/common/ErrorMessage'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { useAuth } from '@/context/AuthContext'
import type { ApiError } from '@/types/api'

export function DashboardPage() {
  const { user, logout } = useAuth()
  const navigate = useNavigate()
  const [isLoggingOut, setIsLoggingOut] = useState(false)
  const [logoutError, setLogoutError] = useState<string | null>(null)

  async function handleLogout() {
    if (isLoggingOut) return
    setIsLoggingOut(true)
    setLogoutError(null)
    try {
      await logout()
      navigate('/login', { replace: true })
    } catch (error) {
      const apiError = error as ApiError
      setLogoutError(apiError.message || 'Logout encountered a server error.')
      navigate('/login', { replace: true })
    } finally {
      setIsLoggingOut(false)
    }
  }

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-start justify-between gap-4">
        <div className="space-y-2">
          <Badge variant="success">Authenticated Session</Badge>
          <h1 className="text-3xl font-bold tracking-tight text-foreground">
            Welcome, {user?.full_name ?? 'User'}
          </h1>
          <p className="text-sm text-muted-foreground">
            Multimodal RAG Based Document Analyser — Authenticated Dashboard
          </p>
        </div>

        <Button variant="outline" onClick={handleLogout} disabled={isLoggingOut}>
          <LogOut className="h-4 w-4" aria-hidden="true" />
          <span>{isLoggingOut ? 'Signing out...' : 'Logout'}</span>
        </Button>
      </section>

      {logoutError ? <ErrorMessage title="Logout notice" message={logoutError} /> : null}

      <div className="grid gap-4 md:grid-cols-2">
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

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <FileText className="h-4 w-4 text-primary" aria-hidden="true" />
              <span>Document Management &amp; RAG</span>
            </CardTitle>
            <CardDescription>Upcoming Phases (Phase 2+)</CardDescription>
          </CardHeader>
          <CardContent>
            <p className="text-sm text-muted-foreground">
              Workspaces, multimodal document uploads (PDF, DOCX, XLSX, CSV, images),
              semantic/hybrid retrieval, and grounded AI chat will be implemented in later stages.
            </p>
          </CardContent>
        </Card>
      </div>

      <BackendHealthCard />
    </div>
  )
}
