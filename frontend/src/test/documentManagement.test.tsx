import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { DocumentStatusBadge } from '@/components/documents/DocumentStatusBadge'
import { AuthProvider } from '@/context/AuthContext'
import { WorkspaceProvider } from '@/context/WorkspaceContext'
import { AppRoutes } from '@/routes/AppRouter'
import { clearAccessToken } from '@/services/apiClient'
import * as authService from '@/services/authService'
import * as documentService from '@/services/documentService'
import * as workspaceService from '@/services/workspaceService'
import type { ApiError } from '@/types/api'
import type { User } from '@/types/auth'
import type { DocumentItem } from '@/types/document'
import type { Workspace } from '@/types/workspace'

vi.mock('@/services/healthService', () => ({
  checkBackendHealth: vi.fn().mockResolvedValue({ status: 'ok' }),
}))

const mockUser: User = {
  id: '11111111-1111-1111-1111-111111111111',
  full_name: 'Jane Doe',
  email: 'jane@example.com',
  is_active: true,
  is_verified: false,
  created_at: '2026-12-18T00:00:00Z',
  updated_at: '2026-12-18T00:00:00Z',
}

const ws1: Workspace = {
  id: 'aaaa1111-1111-1111-1111-111111111111',
  name: 'Research Papers',
  description: 'Scientific PDFs',
  user_id: mockUser.id,
  created_at: '2026-12-18T00:00:00Z',
  updated_at: '2026-12-18T00:00:00Z',
}

const ws2: Workspace = {
  id: 'bbbb2222-2222-2222-2222-222222222222',
  name: 'Financial Reports',
  description: 'Quarterly filings',
  user_id: mockUser.id,
  created_at: '2026-12-18T00:00:00Z',
  updated_at: '2026-12-18T00:00:00Z',
}

const doc1: DocumentItem = {
  id: 'dddd1111-1111-1111-1111-111111111111',
  workspace_id: ws1.id,
  user_id: mockUser.id,
  original_filename: 'architecture-spec.pdf',
  stored_filename: null,
  file_extension: 'pdf',
  mime_type: 'application/pdf',
  file_size_bytes: 2048,
  storage_path: null,
  checksum: null,
  status: 'COMPLETED',
  created_at: '2026-12-18T10:00:00Z',
  updated_at: '2026-12-18T10:00:00Z',
}

function renderApp(initialRoute = '/dashboard') {
  return render(
    <MemoryRouter initialEntries={[initialRoute]}>
      <AuthProvider>
        <WorkspaceProvider>
          <AppRoutes />
        </WorkspaceProvider>
      </AuthProvider>
    </MemoryRouter>,
  )
}

function mockAuthenticatedUser() {
  vi.spyOn(authService, 'refreshAuthToken').mockResolvedValue('valid-access-token')
  vi.spyOn(authService, 'fetchCurrentUser').mockResolvedValue(mockUser)
}

describe('Stage 2.3 — Dashboard, Workspace Selector & Document Library', () => {
  beforeEach(() => {
    clearAccessToken()
    window.localStorage.clear()
    vi.restoreAllMocks()
  })

  it('redirects unauthenticated users from /documents to /login', async () => {
    vi.spyOn(authService, 'refreshAuthToken').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'Unauthorized',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)

    renderApp('/documents')

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })
  })

  it('renders dashboard, loads workspaces, switches workspace, and logs out', async () => {
    const user = userEvent.setup()
    mockAuthenticatedUser()
    vi.spyOn(workspaceService, 'listWorkspaces').mockResolvedValue([ws1, ws2])
    const logoutSpy = vi
      .spyOn(authService, 'logoutUser')
      .mockResolvedValue({ message: 'Logged out successfully.' })

    renderApp('/dashboard')

    await waitFor(() => {
      expect(screen.getByText(/welcome, jane doe/i)).toBeInTheDocument()
    })

    const select = await screen.findByLabelText(/select workspace/i)
    expect(select).toHaveValue(ws1.id)
    expect(screen.getByText('Scientific PDFs')).toBeInTheDocument()

    await user.selectOptions(select, ws2.id)
    expect(select).toHaveValue(ws2.id)
    expect(screen.getByText('Quarterly filings')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /logout/i }))
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })
    expect(logoutSpy).toHaveBeenCalledTimes(1)
  })

  it('handles empty workspace state and creates a new workspace via API', async () => {
    const user = userEvent.setup()
    mockAuthenticatedUser()
    vi.spyOn(workspaceService, 'listWorkspaces').mockResolvedValue([])
    const createSpy = vi.spyOn(workspaceService, 'createWorkspace').mockResolvedValue(ws1)

    renderApp('/dashboard')

    await waitFor(() => {
      expect(
        screen.getByText(/no workspaces yet\. create your first workspace/i),
      ).toBeInTheDocument()
    })

    await user.click(screen.getByRole('button', { name: /new workspace/i }))
    await user.type(screen.getByLabelText(/workspace name/i), 'Research Papers')
    await user.click(screen.getByRole('button', { name: /^create workspace$/i }))

    await waitFor(() => {
      expect(createSpy).toHaveBeenCalledWith({
        name: 'Research Papers',
        description: null,
      })
    })
    expect(await screen.findByLabelText(/select workspace/i)).toHaveValue(ws1.id)
  })

  it('handles workspace API error state cleanly', async () => {
    mockAuthenticatedUser()
    vi.spyOn(workspaceService, 'listWorkspaces').mockRejectedValue({
      code: 'DATABASE_ERROR',
      message: 'Database unavailable',
      status: 503,
      isNetworkError: false,
    } satisfies ApiError)

    renderApp('/dashboard')

    await waitFor(() => {
      expect(screen.getByText('Workspaces unavailable')).toBeInTheDocument()
    })
    expect(screen.getByText('Database unavailable')).toBeInTheDocument()
  })

  it('displays document loading, API records, empty state, and error state', async () => {
    const user = userEvent.setup()
    mockAuthenticatedUser()
    vi.spyOn(workspaceService, 'listWorkspaces').mockResolvedValue([ws1, ws2])

    const docsSpy = vi
      .spyOn(documentService, 'listWorkspaceDocuments')
      .mockImplementationOnce(
        () =>
          new Promise((resolve) => {
            setTimeout(() => resolve([doc1]), 40)
          }),
      )
      .mockResolvedValueOnce([])
      .mockRejectedValueOnce({
        code: 'HTTP_500',
        message: 'Internal server error',
        status: 500,
        isNetworkError: false,
      } satisfies ApiError)

    renderApp('/documents')

    // Loading state
    await waitFor(() => {
      expect(screen.getByText(/loading documents/i)).toBeInTheDocument()
    })

    // Actual API record rendered
    await waitFor(() => {
      expect(screen.getByText('architecture-spec.pdf')).toBeInTheDocument()
    })
    expect(screen.getByText('PDF')).toBeInTheDocument()
    expect(screen.getByText('2.0 KB')).toBeInTheDocument()
    expect(screen.getByText('Completed')).toBeInTheDocument()

    // Switch workspace -> empty state
    const select = screen.getByLabelText(/select workspace/i)
    await user.selectOptions(select, ws2.id)

    await waitFor(() => {
      expect(screen.getByText('No documents yet')).toBeInTheDocument()
    })

    // Refresh -> error state
    await user.click(screen.getByRole('button', { name: /refresh/i }))
    await waitFor(() => {
      expect(screen.getByText('Failed to load documents')).toBeInTheDocument()
    })
    expect(docsSpy).toHaveBeenCalledTimes(3)
  })

  it('renders all backend document status indicators and handles unknown status safely', () => {
    render(
      <div>
        <DocumentStatusBadge status="UPLOADED" />
        <DocumentStatusBadge status="VALIDATING" />
        <DocumentStatusBadge status="PENDING_PROCESSING" />
        <DocumentStatusBadge status="PROCESSING" />
        <DocumentStatusBadge status="COMPLETED" />
        <DocumentStatusBadge status="FAILED" />
        <DocumentStatusBadge status="CUSTOM_UNKNOWN" />
      </div>,
    )

    expect(screen.getByText('Uploaded')).toBeInTheDocument()
    expect(screen.getByText('Validating')).toBeInTheDocument()
    expect(screen.getByText('Pending')).toBeInTheDocument()
    expect(screen.getByText('Processing')).toBeInTheDocument()
    expect(screen.getByText('Completed')).toBeInTheDocument()
    expect(screen.getByText('Failed')).toBeInTheDocument()
    expect(screen.getByText('CUSTOM_UNKNOWN')).toBeInTheDocument()
  })
})
