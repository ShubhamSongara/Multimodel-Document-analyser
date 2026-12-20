import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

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
import { getMaxUploadSizeBytes, validateSelectedFile } from '@/utils/uploadPolicy'

vi.mock('@/services/healthService', () => ({
  checkBackendHealth: vi.fn().mockResolvedValue({ status: 'ok' }),
}))

const mockUser: User = {
  id: '11111111-1111-1111-1111-111111111111',
  full_name: 'Jane Doe',
  email: 'jane@example.com',
  is_active: true,
  is_verified: false,
  created_at: '2026-12-19T00:00:00Z',
  updated_at: '2026-12-19T00:00:00Z',
}

const mockWorkspace: Workspace = {
  id: 'aaaa1111-1111-1111-1111-111111111111',
  name: 'Phase 3 Workspace',
  description: 'Upload testing workspace',
  user_id: mockUser.id,
  created_at: '2026-12-19T00:00:00Z',
  updated_at: '2026-12-19T00:00:00Z',
}

const uploadedDoc: DocumentItem = {
  id: 'dddd1111-1111-1111-1111-111111111111',
  workspace_id: mockWorkspace.id,
  user_id: mockUser.id,
  original_filename: 'report.pdf',
  file_extension: 'pdf',
  mime_type: 'application/pdf',
  file_size_bytes: 512,
  checksum: 'abc123',
  status: 'PENDING_PROCESSING',
  created_at: '2026-12-19T12:00:00Z',
  updated_at: '2026-12-19T12:00:00Z',
}

function renderDocumentLibrary() {
  return render(
    <MemoryRouter initialEntries={['/documents']}>
      <AuthProvider>
        <WorkspaceProvider>
          <AppRoutes />
        </WorkspaceProvider>
      </AuthProvider>
    </MemoryRouter>,
  )
}

function mockAuthAndWorkspace() {
  vi.spyOn(authService, 'refreshAuthToken').mockResolvedValue('valid-token')
  vi.spyOn(authService, 'fetchCurrentUser').mockResolvedValue(mockUser)
  vi.spyOn(workspaceService, 'listWorkspaces').mockResolvedValue([mockWorkspace])
}

describe('Phase 3.3 — Upload Policy & Client Validation', () => {
  it('accepts all 9 supported formats and rejects unsupported, empty, oversized, and duplicate files', () => {
    const validFiles = [
      'a.pdf',
      'b.docx',
      'c.xlsx',
      'd.csv',
      'e.txt',
      'f.md',
      'g.markdown',
      'h.png',
      'i.jpg',
      'j.JPEG',
    ]

    for (const name of validFiles) {
      const f = new File(['content'], name, { type: 'application/octet-stream' })
      expect(validateSelectedFile(f, new Set())).toBeNull()
    }

    const exe = new File(['MZ'], 'evil.exe')
    expect(validateSelectedFile(exe, new Set())).toMatch(/unsupported file format/i)

    const empty = new File([], 'empty.pdf')
    expect(validateSelectedFile(empty, new Set())).toMatch(/empty files/i)

    const dup = new File(['data'], 'Report.PDF')
    expect(validateSelectedFile(dup, new Set(['report.pdf']))).toMatch(/already in the upload queue/i)

    const tooBig = new File(['x'], 'huge.txt')
    Object.defineProperty(tooBig, 'size', { value: getMaxUploadSizeBytes() + 1 })
    expect(validateSelectedFile(tooBig, new Set())).toMatch(/exceeds the maximum allowed size/i)
  })
})

describe('Phase 3.3 — Upload UI, Progress, Retry & Deletion', () => {
  beforeEach(() => {
    clearAccessToken()
    window.localStorage.clear()
    vi.restoreAllMocks()
  })

  it('queues files via drag-and-drop, tracks real progress, refreshes list, and handles retry', async () => {
    const user = userEvent.setup()
    mockAuthAndWorkspace()

    const listSpy = vi
      .spyOn(documentService, 'listWorkspaceDocuments')
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([uploadedDoc])

    const uploadSpy = vi
      .spyOn(documentService, 'uploadWorkspaceDocument')
      .mockImplementationOnce(async (_wsId, _file, onProgress) => {
        onProgress?.(50)
        throw {
          code: 'INVALID_FILE',
          message: 'File content does not match PDF format.',
          status: 400,
          isNetworkError: false,
        } satisfies ApiError
      })
      .mockImplementationOnce(async (_wsId, _file, onProgress) => {
        onProgress?.(50)
        onProgress?.(100)
        return uploadedDoc
      })

    renderDocumentLibrary()

    const dropzone = await screen.findByRole('button', {
      name: /upload files by clicking or dragging and dropping/i,
    })

    const pdfFile = new File(['%PDF-1.4'], 'report.pdf', { type: 'application/pdf' })
    const badFile = new File(['bad'], 'script.exe', { type: 'application/octet-stream' })

    fireEvent.drop(dropzone, {
      dataTransfer: { files: [pdfFile, badFile] },
    })

    // Both appear in queue; badFile is marked invalid and removable
    expect(screen.getByText('report.pdf')).toBeInTheDocument()
    expect(screen.getByText('script.exe')).toBeInTheDocument()
    expect(screen.getByText(/unsupported file format/i)).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /remove script\.exe/i }))
    expect(screen.queryByText('script.exe')).not.toBeInTheDocument()

    // First upload attempt fails -> preserves Retry button and error message
    await user.click(screen.getByRole('button', { name: /upload 1 file/i }))

    await waitFor(() => {
      expect(screen.getByText('File content does not match PDF format.')).toBeInTheDocument()
    })
    expect(screen.getByRole('button', { name: /retry report\.pdf/i })).toBeInTheDocument()

    // Retry succeeds -> refreshes document list and shows Pending status
    await user.click(screen.getByRole('button', { name: /retry report\.pdf/i }))

    await waitFor(() => {
      expect(listSpy).toHaveBeenCalledTimes(2)
    })
    expect(await screen.findByText('Pending')).toBeInTheDocument()
    expect(screen.queryByText('Completed')).not.toBeInTheDocument()
    expect(uploadSpy).toHaveBeenCalledTimes(2)
  })

  it('handles frontend network failure during upload without marking document uploaded', async () => {
    const user = userEvent.setup()
    mockAuthAndWorkspace()

    vi.spyOn(documentService, 'listWorkspaceDocuments').mockResolvedValue([])
    vi.spyOn(documentService, 'uploadWorkspaceDocument').mockRejectedValue({
      code: 'NETWORK_ERROR',
      message: 'Unable to reach the backend server. Ensure FastAPI is running and CORS is configured.',
      isNetworkError: true,
    } satisfies ApiError)

    renderDocumentLibrary()

    const dropzone = await screen.findByRole('button', {
      name: /upload files by clicking or dragging and dropping/i,
    })

    const txtFile = new File(['hello'], 'notes.txt', { type: 'text/plain' })
    fireEvent.drop(dropzone, { dataTransfer: { files: [txtFile] } })

    await user.click(screen.getByRole('button', { name: /upload 1 file/i }))

    await waitFor(() => {
      expect(
        screen.getByText(/unable to reach the backend server/i),
      ).toBeInTheDocument()
    })
    expect(screen.getByRole('button', { name: /retry notes\.txt/i })).toBeInTheDocument()
    expect(screen.queryByText(/uploaded to phase 3 workspace/i)).not.toBeInTheDocument()
  })

  it('requires confirmation before deleting a document and handles failure safely', async () => {
    const user = userEvent.setup()
    mockAuthAndWorkspace()

    const listSpy = vi
      .spyOn(documentService, 'listWorkspaceDocuments')
      .mockResolvedValueOnce([uploadedDoc])
      .mockResolvedValueOnce([])

    const deleteSpy = vi
      .spyOn(documentService, 'deleteDocument')
      .mockRejectedValueOnce({
        code: 'STORAGE_ERROR',
        message: 'Stored document file is missing.',
        status: 500,
        isNetworkError: false,
      } satisfies ApiError)
      .mockResolvedValueOnce(undefined)

    renderDocumentLibrary()

    expect(await screen.findByText('report.pdf')).toBeInTheDocument()

    // Cancel confirmation does not delete
    await user.click(screen.getByRole('button', { name: /delete report\.pdf/i }))
    expect(screen.getByText(/delete document\?/i)).toBeInTheDocument()
    await user.click(screen.getByRole('button', { name: /^cancel$/i }))
    expect(deleteSpy).not.toHaveBeenCalled()

    // Confirm -> first call fails, document remains in list
    await user.click(screen.getByRole('button', { name: /delete report\.pdf/i }))
    await user.click(screen.getByRole('button', { name: /^delete document$/i }))

    await waitFor(() => {
      expect(screen.getByText('Stored document file is missing.')).toBeInTheDocument()
    })
    expect(screen.getByText('report.pdf')).toBeInTheDocument()

    // Second confirm succeeds -> document removed after refresh
    await user.click(screen.getByRole('button', { name: /delete report\.pdf/i }))
    await user.click(screen.getByRole('button', { name: /^delete document$/i }))

    await waitFor(() => {
      expect(screen.getByText('Deleted "report.pdf".')).toBeInTheDocument()
    })
    expect(listSpy).toHaveBeenCalledTimes(2)
    expect(screen.getByText('No documents yet')).toBeInTheDocument()
  })
})
