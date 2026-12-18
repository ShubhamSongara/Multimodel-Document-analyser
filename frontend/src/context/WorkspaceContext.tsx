import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'

import { useAuth } from '@/context/AuthContext'
import { createWorkspace, listWorkspaces } from '@/services/workspaceService'
import type { ApiError } from '@/types/api'
import type { Workspace, WorkspaceCreateRequest } from '@/types/workspace'

const SELECTED_WORKSPACE_STORAGE_KEY = 'selected_workspace_id'

interface WorkspaceContextValue {
  workspaces: Workspace[]
  selectedWorkspace: Workspace | null
  selectedWorkspaceId: string | null
  isLoading: boolean
  error: ApiError | null
  selectWorkspace: (workspaceId: string) => void
  refreshWorkspaces: () => void
  createNewWorkspace: (payload: WorkspaceCreateRequest) => Promise<Workspace>
}

const WorkspaceContext = createContext<WorkspaceContextValue | undefined>(undefined)

function readStoredWorkspaceId(): string | null {
  try {
    return window.localStorage.getItem(SELECTED_WORKSPACE_STORAGE_KEY)
  } catch {
    return null
  }
}

function writeStoredWorkspaceId(workspaceId: string | null): void {
  try {
    if (workspaceId) {
      window.localStorage.setItem(SELECTED_WORKSPACE_STORAGE_KEY, workspaceId)
    } else {
      window.localStorage.removeItem(SELECTED_WORKSPACE_STORAGE_KEY)
    }
  } catch {
    // Ignore storage errors in restricted environments.
  }
}

export function WorkspaceProvider({ children }: { children: ReactNode }) {
  const { isAuthenticated } = useAuth()
  const [workspaces, setWorkspaces] = useState<Workspace[]>([])
  const [selectedWorkspaceId, setSelectedWorkspaceId] = useState<string | null>(() =>
    readStoredWorkspaceId(),
  )
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState<ApiError | null>(null)
  const [fetchVersion, setFetchVersion] = useState(0)

  const refreshWorkspaces = useCallback(() => {
    setFetchVersion((prev) => prev + 1)
  }, [])

  const selectWorkspace = useCallback((workspaceId: string) => {
    setSelectedWorkspaceId(workspaceId)
    writeStoredWorkspaceId(workspaceId)
  }, [])

  useEffect(() => {
    if (!isAuthenticated) {
      setWorkspaces([])
      setError(null)
      setIsLoading(false)
      return
    }

    const controller = new AbortController()

    async function loadWorkspaces() {
      setIsLoading(true)
      setError(null)
      try {
        const items = await listWorkspaces(controller.signal)
        if (controller.signal.aborted) return

        setWorkspaces(items)
        setSelectedWorkspaceId((currentId) => {
          const validCurrent = items.find((w) => w.id === currentId)?.id
          const nextId = validCurrent ?? items[0]?.id ?? null
          writeStoredWorkspaceId(nextId)
          return nextId
        })
      } catch (err) {
        if (controller.signal.aborted) return
        const apiError = err as ApiError
        if (apiError.code !== 'REQUEST_CANCELED') {
          setError(apiError)
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsLoading(false)
        }
      }
    }

    void loadWorkspaces()
    return () => controller.abort()
  }, [isAuthenticated, fetchVersion])

  const createNewWorkspace = useCallback(
    async (payload: WorkspaceCreateRequest): Promise<Workspace> => {
      const created = await createWorkspace(payload)
      setWorkspaces((prev) => [created, ...prev])
      setSelectedWorkspaceId(created.id)
      writeStoredWorkspaceId(created.id)
      return created
    },
    [],
  )

  const selectedWorkspace = useMemo(
    () => workspaces.find((ws) => ws.id === selectedWorkspaceId) ?? null,
    [workspaces, selectedWorkspaceId],
  )

  const value = useMemo<WorkspaceContextValue>(
    () => ({
      workspaces,
      selectedWorkspace,
      selectedWorkspaceId: selectedWorkspace?.id ?? null,
      isLoading,
      error,
      selectWorkspace,
      refreshWorkspaces,
      createNewWorkspace,
    }),
    [
      workspaces,
      selectedWorkspace,
      isLoading,
      error,
      selectWorkspace,
      refreshWorkspaces,
      createNewWorkspace,
    ],
  )

  return <WorkspaceContext.Provider value={value}>{children}</WorkspaceContext.Provider>
}

export function useWorkspaces(): WorkspaceContextValue {
  const context = useContext(WorkspaceContext)
  if (!context) {
    throw new Error('useWorkspaces must be used within a WorkspaceProvider.')
  }
  return context
}
