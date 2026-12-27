import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { ChatPage } from '@/pages/ChatPage'
import * as chatService from '@/services/chatService'
import { useWorkspaces } from '@/context/WorkspaceContext'
import { useWorkspaceDocuments } from '@/hooks/useWorkspaceDocuments'

vi.mock('@/context/WorkspaceContext', () => ({
  useWorkspaces: vi.fn(),
}))

vi.mock('@/hooks/useWorkspaceDocuments', () => ({
  useWorkspaceDocuments: vi.fn(),
}))

vi.mock('@/services/chatService', () => ({
  listWorkspaceChats: vi.fn(),
  createChat: vi.fn(),
  updateChat: vi.fn(),
  deleteChat: vi.fn(),
  listChatMessages: vi.fn(),
  sendChatMessage: vi.fn(),
  previewCitationSource: vi.fn(),
}))

const MOCK_WORKSPACE = {
  id: 'ws-1',
  user_id: 'u-1',
  name: 'Finance WS',
  description: 'Financial docs',
  created_at: '2026-12-25T00:00:00Z',
  updated_at: '2026-12-25T00:00:00Z',
}

const MOCK_DOC = {
  id: 'doc-1',
  workspace_id: 'ws-1',
  user_id: 'u-1',
  original_filename: 'q4_report.pdf',
  file_extension: '.pdf',
  mime_type: 'application/pdf',
  file_size_bytes: 1024,
  checksum: null,
  status: 'COMPLETED',
  created_at: '2026-12-25T00:00:00Z',
  updated_at: '2026-12-25T00:00:00Z',
}

describe('ChatPage (Phase 9 Stage 9.2)', () => {
  beforeEach(() => {
    vi.clearAllMocks()
    vi.mocked(useWorkspaces).mockReturnValue({
      workspaces: [MOCK_WORKSPACE],
      selectedWorkspace: MOCK_WORKSPACE,
      selectedWorkspaceId: MOCK_WORKSPACE.id,
      isLoading: false,
      error: null,
      selectWorkspace: vi.fn(),
      refreshWorkspaces: vi.fn(),
      createNewWorkspace: vi.fn(),
    })
    vi.mocked(useWorkspaceDocuments).mockReturnValue({
      documents: [MOCK_DOC],
      isLoading: false,
      error: null,
      refresh: vi.fn(),
    })
    vi.mocked(chatService.listWorkspaceChats).mockResolvedValue({
      items: [],
      total: 0,
      limit: 30,
      offset: 0,
    })
  })

  it('sends a message, renders grounded answer + citations, and opens source preview', async () => {
    const user = userEvent.setup()
    const createdChat = {
      id: 'chat-1',
      workspace_id: 'ws-1',
      user_id: 'u-1',
      title: 'What is Q4 revenue?',
      summary: null,
      selected_document_ids: null,
      created_at: '2026-12-25T00:00:00Z',
      updated_at: '2026-12-25T00:00:00Z',
    }
    vi.mocked(chatService.createChat).mockResolvedValue(createdChat)
    vi.mocked(chatService.listChatMessages).mockResolvedValue({
      chat_id: 'chat-1',
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
    })
    vi.mocked(chatService.sendChatMessage).mockResolvedValue({
      chat: createdChat,
      user_message: {
        id: 'm-1',
        chat_id: 'chat-1',
        role: 'user',
        content: 'What is Q4 revenue?',
        sequence: 1,
        answer_status: null,
        citations: [],
        claim_verification: [],
        document_ids: null,
        warnings: [],
        metadata: {},
        created_at: '2026-12-25T00:00:00Z',
      },
      assistant_message: {
        id: 'm-2',
        chat_id: 'chat-1',
        role: 'assistant',
        content: 'Q4 revenue was ₹12,50,000.',
        sequence: 2,
        answer_status: 'SUPPORTED',
        citations: [
          {
            citation_id: 'C1',
            evidence_id: 'E1',
            chunk_id: 'chunk-1',
            document_id: 'doc-1',
            document_name: 'q4_report.pdf',
            source_file: 'q4_report.pdf',
            page_number: 4,
            sheet_name: null,
            row_start: null,
            row_end: null,
            section_heading: 'Revenue',
            chunk_type: 'pdf_page',
            supporting_quote: 'Q4 revenue was ₹12,50,000.',
            is_excerpt: false,
          },
        ],
        claim_verification: [],
        document_ids: null,
        warnings: [],
        metadata: {},
        created_at: '2026-12-25T00:00:01Z',
      },
    })
    vi.mocked(chatService.previewCitationSource).mockResolvedValue({
      document_id: 'doc-1',
      document_name: 'q4_report.pdf',
      file_extension: '.pdf',
      mime_type: 'application/pdf',
      status: 'COMPLETED',
      chunk_id: 'chunk-1',
      page_number: 4,
      sheet_name: null,
      row_start: null,
      row_end: null,
      section_heading: 'Revenue',
      chunk_type: 'pdf_page',
      content: 'Full canonical chunk: Q4 revenue was ₹12,50,000.',
      preview_kind: 'chunk_text',
    })

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Routes>
          <Route path="/chat" element={<ChatPage />} />
        </Routes>
      </MemoryRouter>,
    )

    const input = await screen.findByLabelText('Message input')
    await user.type(input, 'What is Q4 revenue?')
    await user.click(screen.getByRole('button', { name: /send/i }))

    expect(await screen.findByText('Q4 revenue was ₹12,50,000.')).toBeInTheDocument()
    expect(screen.getByText('Page 4')).toBeInTheDocument()

    await user.click(screen.getByRole('button', { name: /view source/i }))
    expect(
      await screen.findByText('Full canonical chunk: Q4 revenue was ₹12,50,000.'),
    ).toBeInTheDocument()
  })

  it('shows error and retry button when message submission fails', async () => {
    const user = userEvent.setup()
    const createdChat = {
      id: 'chat-2',
      workspace_id: 'ws-1',
      user_id: 'u-1',
      title: null,
      summary: null,
      selected_document_ids: null,
      created_at: '2026-12-25T00:00:00Z',
      updated_at: '2026-12-25T00:00:00Z',
    }
    vi.mocked(chatService.createChat).mockResolvedValue(createdChat)
    vi.mocked(chatService.listChatMessages).mockResolvedValue({
      chat_id: 'chat-2',
      items: [],
      total: 0,
      limit: 50,
      offset: 0,
    })
    vi.mocked(chatService.sendChatMessage).mockRejectedValueOnce(new Error('Gemini 429 quota'))

    render(
      <MemoryRouter initialEntries={['/chat']}>
        <Routes>
          <Route path="/chat" element={<ChatPage />} />
        </Routes>
      </MemoryRouter>,
    )

    const input = await screen.findByLabelText('Message input')
    await user.type(input, 'Retryable question')
    await user.click(screen.getByRole('button', { name: /send/i }))

    await waitFor(() => {
      expect(screen.getByText('Gemini 429 quota')).toBeInTheDocument()
    })
    expect(screen.getByRole('button', { name: /retry last question/i })).toBeInTheDocument()
  })
})
