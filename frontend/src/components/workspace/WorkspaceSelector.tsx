import { useId, useState, type FormEvent } from 'react'
import { FolderKanban, Plus, X } from 'lucide-react'

import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useWorkspaces } from '@/context/WorkspaceContext'
import type { ApiError } from '@/types/api'

export function WorkspaceSelector() {
  const {
    workspaces,
    selectedWorkspaceId,
    isLoading,
    error,
    selectWorkspace,
    refreshWorkspaces,
    createNewWorkspace,
  } = useWorkspaces()

  const selectId = useId()
  const nameInputId = useId()
  const descInputId = useId()

  const [showCreateForm, setShowCreateForm] = useState(false)
  const [name, setName] = useState('')
  const [description, setDescription] = useState('')
  const [formError, setFormError] = useState<string | null>(null)
  const [isCreating, setIsCreating] = useState(false)

  async function handleCreateSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (isCreating) return

    const trimmedName = name.trim()
    if (!trimmedName) {
      setFormError('Workspace name is required.')
      return
    }
    if (trimmedName.length > 120) {
      setFormError('Workspace name must be 120 characters or fewer.')
      return
    }

    setFormError(null)
    setIsCreating(true)
    try {
      await createNewWorkspace({
        name: trimmedName,
        description: description.trim() || null,
      })
      setName('')
      setDescription('')
      setShowCreateForm(false)
    } catch (err) {
      const apiError = err as ApiError
      setFormError(apiError.message || 'Failed to create workspace.')
    } finally {
      setIsCreating(false)
    }
  }

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <Label htmlFor={selectId} className="flex items-center gap-1.5 text-xs uppercase tracking-wider text-muted-foreground">
          <FolderKanban className="h-3.5 w-3.5" aria-hidden="true" />
          <span>Workspace</span>
        </Label>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className="h-7 px-2 text-xs"
          onClick={() => {
            setShowCreateForm((prev) => !prev)
            setFormError(null)
          }}
          aria-expanded={showCreateForm}
          aria-label={showCreateForm ? 'Cancel create workspace' : 'New workspace'}
        >
          {showCreateForm ? (
            <>
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              <span>Cancel</span>
            </>
          ) : (
            <>
              <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              <span>New</span>
            </>
          )}
        </Button>
      </div>

      {isLoading ? (
        <LoadingSpinner label="Loading workspaces..." />
      ) : error ? (
        <ErrorMessage
          title="Workspaces unavailable"
          message={error.message}
          code={error.code}
          onRetry={refreshWorkspaces}
        />
      ) : workspaces.length === 0 ? (
        <div className="rounded-lg border border-dashed bg-muted/30 p-3 text-xs text-muted-foreground">
          No workspaces yet. Create your first workspace to organize documents.
        </div>
      ) : (
        <select
          id={selectId}
          aria-label="Select workspace"
          value={selectedWorkspaceId ?? ''}
          onChange={(e) => selectWorkspace(e.target.value)}
          className="flex h-9 w-full rounded-md border border-input bg-background px-3 py-1 text-sm shadow-xs focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          {workspaces.map((ws) => (
            <option key={ws.id} value={ws.id}>
              {ws.name}
            </option>
          ))}
        </select>
      )}

      {showCreateForm ? (
        <form
          onSubmit={handleCreateSubmit}
          noValidate
          className="space-y-2.5 rounded-lg border bg-muted/30 p-3"
        >
          <div className="space-y-1">
            <Label htmlFor={nameInputId} className="text-xs">
              Workspace name
            </Label>
            <Input
              id={nameInputId}
              name="workspace_name"
              placeholder="e.g. Financial Reports"
              value={name}
              onChange={(e) => {
                setName(e.target.value)
                if (formError) setFormError(null)
              }}
              disabled={isCreating}
              required
            />
          </div>

          <div className="space-y-1">
            <Label htmlFor={descInputId} className="text-xs">
              Description (optional)
            </Label>
            <Input
              id={descInputId}
              name="workspace_description"
              placeholder="Short description"
              value={description}
              onChange={(e) => setDescription(e.target.value)}
              disabled={isCreating}
            />
          </div>

          {formError ? (
            <p role="alert" className="text-xs text-red-600">
              {formError}
            </p>
          ) : null}

          <Button type="submit" size="sm" className="w-full" disabled={isCreating}>
            {isCreating ? 'Creating...' : 'Create workspace'}
          </Button>
        </form>
      ) : null}
    </div>
  )
}
