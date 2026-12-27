import { useCallback, useEffect, useRef, useState } from 'react'
import { MessageSquarePlus, Send, Trash2 } from 'lucide-react'

import { ChatMessageBubble } from '@/components/chat/ChatMessageBubble'
import { DocumentScopeSelector } from '@/components/chat/DocumentScopeSelector'
import { SourcePreviewModal } from '@/components/chat/SourcePreviewModal'
import { ConfirmDialog } from '@/components/common/ConfirmDialog'
import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Button } from '@/components/ui/button'
import { useWorkspaces } from '@/context/WorkspaceContext'
import { useWorkspaceDocuments } from '@/hooks/useWorkspaceDocuments'
import {
  createChat,
  deleteChat,
  listChatMessages,
  listWorkspaceChats,
  previewCitationSource,
  sendChatMessage,
  updateChat,
} from '@/services/chatService'
import type {
  ChatItem,
  CitationItem,
  DocumentSourcePreview,
  MessageItem,
} from '@/types/chat'
import { cn } from '@/utils/cn'

export function ChatPage() {
  const { selectedWorkspace: activeWorkspace, isLoading: isWorkspaceLoading } = useWorkspaces()
  const { documents, isLoading: isDocsLoading } = useWorkspaceDocuments(
    activeWorkspace?.id ?? null,
  )

  const [chats, setChats] = useState<ChatItem[]>([])
  const [activeChatId, setActiveChatId] = useState<string | null>(null)
  const [messages, setMessages] = useState<MessageItem[]>([])
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
  const [draft, setDraft] = useState('')
  const [lastFailedPrompt, setLastFailedPrompt] = useState<string | null>(null)

  const [isChatsLoading, setIsChatsLoading] = useState(false)
  const [isMessagesLoading, setIsMessagesLoading] = useState(false)
  const [isSending, setIsSending] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [chatToDelete, setChatToDelete] = useState<ChatItem | null>(null)
  const [isDeleting, setIsDeleting] = useState(false)

  const [previewOpen, setPreviewOpen] = useState(false)
  const [previewLoading, setPreviewLoading] = useState(false)
  const [previewError, setPreviewError] = useState<string | null>(null)
  const [previewData, setPreviewData] = useState<DocumentSourcePreview | null>(null)

  const messagesEndRef = useRef<HTMLDivElement | null>(null)
  const skipNextLoadChatIdRef = useRef<string | null>(null)

  const activeChat = chats.find((c) => c.id === activeChatId) ?? null

  const loadChats = useCallback(async (workspaceId: string, signal?: AbortSignal) => {
    setIsChatsLoading(true)
    setError(null)
    try {
      const res = await listWorkspaceChats(workspaceId, 30, 0, signal)
      setChats(res.items)
      setActiveChatId((prev) => {
        if (prev && res.items.some((c) => c.id === prev)) return prev
        return res.items[0]?.id ?? null
      })
    } catch (err) {
      if ((err as { name?: string })?.name === 'CanceledError') return
      setError(err instanceof Error ? err.message : 'Failed to load conversations.')
    } finally {
      setIsChatsLoading(false)
    }
  }, [])

  useEffect(() => {
    if (!activeWorkspace) {
      setChats([])
      setActiveChatId(null)
      setMessages([])
      setSelectedDocIds([])
      return
    }
    const controller = new AbortController()
    void loadChats(activeWorkspace.id, controller.signal)
    return () => controller.abort()
  }, [activeWorkspace, loadChats])

  useEffect(() => {
    if (!activeChatId) {
      setMessages([])
      return
    }
    if (skipNextLoadChatIdRef.current === activeChatId) {
      skipNextLoadChatIdRef.current = null
      return
    }
    const currentChat = chats.find((c) => c.id === activeChatId)
    setSelectedDocIds(currentChat?.selected_document_ids ?? [])

    const controller = new AbortController()
    setIsMessagesLoading(true)
    setError(null)
    listChatMessages(activeChatId, 50, 0, controller.signal)
      .then((res) => {
        setMessages(res.items)
      })
      .catch((err) => {
        if ((err as { name?: string })?.name === 'CanceledError') return
        setError(err instanceof Error ? err.message : 'Failed to load messages.')
      })
      .finally(() => {
        setIsMessagesLoading(false)
      })

    return () => controller.abort()
  }, [activeChatId])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView?.({ behavior: 'smooth' })
  }, [messages.length, isSending])

  async function handleNewChat() {
    if (!activeWorkspace || isSending) return
    setError(null)
    setLastFailedPrompt(null)
    try {
      const created = await createChat(activeWorkspace.id, undefined, null)
      setChats((prev) => [created, ...prev])
      setActiveChatId(created.id)
      setMessages([])
      setSelectedDocIds([])
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create conversation.')
    }
  }

  async function handleScopeChange(nextIds: string[]) {
    setSelectedDocIds(nextIds)
    if (!activeChatId) return
    try {
      const updated = await updateChat(activeChatId, {
        document_ids: nextIds.length > 0 ? nextIds : null,
      })
      setChats((prev) => prev.map((c) => (c.id === updated.id ? updated : c)))
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update document selection.')
    }
  }

  async function submitMessage(textToSend: string) {
    const trimmed = textToSend.trim()
    if (!activeWorkspace || !trimmed || isSending) return

    setIsSending(true)
    setError(null)
    setLastFailedPrompt(null)

    try {
      let targetChatId = activeChatId
      if (!targetChatId) {
        const created = await createChat(
          activeWorkspace.id,
          undefined,
          selectedDocIds.length > 0 ? selectedDocIds : null,
        )
        skipNextLoadChatIdRef.current = created.id
        setChats((prev) => [created, ...prev])
        targetChatId = created.id
        setActiveChatId(created.id)
      }

      const res = await sendChatMessage(
        targetChatId,
        trimmed,
        selectedDocIds.length > 0 ? selectedDocIds : null,
      )
      setDraft('')
      setChats((prev) => {
        const without = prev.filter((c) => c.id !== res.chat.id)
        return [res.chat, ...without]
      })
      setMessages((prev) => [...prev, res.user_message, res.assistant_message])
    } catch (err) {
      setLastFailedPrompt(trimmed)
      setError(err instanceof Error ? err.message : 'Failed to generate response.')
    } finally {
      setIsSending(false)
    }
  }

  async function handleConfirmDeleteChat() {
    if (!chatToDelete || isDeleting) return
    setIsDeleting(true)
    setError(null)
    try {
      await deleteChat(chatToDelete.id)
      setChats((prev) => {
        const remaining = prev.filter((c) => c.id !== chatToDelete.id)
        if (activeChatId === chatToDelete.id) {
          setActiveChatId(remaining[0]?.id ?? null)
        }
        return remaining
      })
      setChatToDelete(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete conversation.')
    } finally {
      setIsDeleting(false)
    }
  }

  async function handleOpenPreview(citation: CitationItem) {
    setPreviewOpen(true)
    setPreviewLoading(true)
    setPreviewError(null)
    setPreviewData(null)
    try {
      const data = await previewCitationSource(citation.document_id, citation.chunk_id)
      setPreviewData(data)
    } catch (err) {
      setPreviewError(
        err instanceof Error ? err.message : 'Source document is unavailable or deleted.',
      )
    } finally {
      setPreviewLoading(false)
    }
  }

  if (isWorkspaceLoading) {
    return (
      <div className="flex min-h-[50vh] items-center justify-center">
        <LoadingSpinner label="Loading workspace..." />
      </div>
    )
  }

  if (!activeWorkspace) {
    return (
      <div className="rounded-lg border bg-card p-6 text-sm text-muted-foreground">
        Select or create a workspace in the sidebar to start chatting with your documents.
      </div>
    )
  }

  return (
    <div className="flex h-[calc(100vh-8rem)] min-h-[520px] flex-col gap-4 lg:flex-row">
      {/* Left conversation sidebar */}
      <section
        aria-label="Conversation history"
        className="flex w-full shrink-0 flex-col rounded-lg border bg-card lg:w-72"
      >
        <div className="flex items-center justify-between border-b p-3">
          <h2 className="text-sm font-semibold text-foreground">Conversations</h2>
          <Button
            type="button"
            size="sm"
            onClick={() => void handleNewChat()}
            disabled={isSending}
          >
            <MessageSquarePlus className="mr-1.5 h-4 w-4" aria-hidden="true" />
            New Chat
          </Button>
        </div>

        <div className="flex-1 overflow-y-auto p-2 space-y-1">
          {isChatsLoading ? (
            <div className="py-6 flex justify-center">
              <LoadingSpinner label="Loading chats..." />
            </div>
          ) : chats.length === 0 ? (
            <p className="px-2 py-6 text-center text-xs text-muted-foreground">
              No conversations yet. Start a new chat to ask questions.
            </p>
          ) : (
            chats.map((chat) => {
              const isActive = chat.id === activeChatId
              return (
                <div
                  key={chat.id}
                  className={cn(
                    'group flex items-center justify-between gap-1 rounded-md px-2.5 py-2 text-xs transition-colors',
                    isActive
                      ? 'bg-secondary text-foreground font-medium'
                      : 'text-muted-foreground hover:bg-accent hover:text-foreground',
                  )}
                >
                  <button
                    type="button"
                    onClick={() => setActiveChatId(chat.id)}
                    className="min-w-0 flex-1 text-left truncate"
                  >
                    {chat.title || 'New Conversation'}
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${chat.title || 'conversation'}`}
                    onClick={() => setChatToDelete(chat)}
                    className="rounded p-1 text-muted-foreground opacity-70 hover:bg-destructive/10 hover:text-destructive group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
                  </button>
                </div>
              )
            })
          )}
        </div>
      </section>

      {/* Main chat area */}
      <section className="flex min-w-0 flex-1 flex-col rounded-lg border bg-card">
        <header className="space-y-2.5 border-b p-4">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <h1 className="truncate text-base font-semibold text-foreground">
                {activeChat?.title || 'New Conversation'}
              </h1>
              <p className="text-xs text-muted-foreground">
                Workspace: {activeWorkspace.name}
              </p>
            </div>
          </div>

          {!isDocsLoading ? (
            <DocumentScopeSelector
              documents={documents}
              selectedIds={selectedDocIds}
              disabled={isSending}
              onChange={(ids) => void handleScopeChange(ids)}
            />
          ) : null}
        </header>

        <div className="flex-1 overflow-y-auto p-4 space-y-4">
          {error ? (
            <div className="space-y-2">
              <ErrorMessage message={error} />
              {lastFailedPrompt ? (
                <Button
                  type="button"
                  variant="outline"
                  size="sm"
                  onClick={() => void submitMessage(lastFailedPrompt)}
                >
                  Retry last question
                </Button>
              ) : null}
            </div>
          ) : null}

          {isMessagesLoading ? (
            <div className="flex justify-center py-10">
              <LoadingSpinner label="Loading conversation history..." />
            </div>
          ) : messages.length === 0 ? (
            <div className="flex h-full min-h-[200px] flex-col items-center justify-center text-center px-4">
              <p className="text-sm font-medium text-foreground">
                Ask a grounded question about your documents
              </p>
              <p className="mt-1 max-w-md text-xs text-muted-foreground">
                Answers are generated from retrieved document chunks and include verified
                citations to pages, sheets, and rows.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <ChatMessageBubble
                key={msg.id}
                message={msg}
                onOpenPreview={(cit) => void handleOpenPreview(cit)}
              />
            ))
          )}

          {isSending ? (
            <div className="flex items-center gap-2 text-xs text-muted-foreground">
              <LoadingSpinner label="Retrieving evidence and verifying answer..." />
            </div>
          ) : null}
          <div ref={messagesEndRef} />
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault()
            void submitMessage(draft)
          }}
          className="border-t p-3"
        >
          <div className="flex items-end gap-2">
            <textarea
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault()
                  void submitMessage(draft)
                }
              }}
              placeholder="Ask a question about your documents... (Enter to send, Shift+Enter for new line)"
              rows={2}
              disabled={isSending}
              aria-label="Message input"
              className="flex-1 resize-none rounded-md border bg-background px-3 py-2 text-sm text-foreground placeholder:text-muted-foreground focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring disabled:opacity-50"
            />
            <Button type="submit" disabled={isSending || !draft.trim()}>
              <Send className="mr-1.5 h-4 w-4" aria-hidden="true" />
              Send
            </Button>
          </div>
        </form>
      </section>

      <ConfirmDialog
        open={Boolean(chatToDelete)}
        title="Delete conversation"
        description={`Delete "${chatToDelete?.title || 'New Conversation'}"? Source documents and vector embeddings will not be affected.`}
        confirmLabel={isDeleting ? 'Deleting...' : 'Delete'}
        isLoading={isDeleting}
        onConfirm={() => void handleConfirmDeleteChat()}
        onCancel={() => setChatToDelete(null)}
      />

      <SourcePreviewModal
        isOpen={previewOpen}
        isLoading={previewLoading}
        error={previewError}
        preview={previewData}
        onClose={() => setPreviewOpen(false)}
      />
    </div>
  )
}
