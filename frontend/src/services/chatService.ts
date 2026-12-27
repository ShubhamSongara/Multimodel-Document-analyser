import { apiClient, normalizeApiError } from '@/services/apiClient'
import type {
  ChatItem,
  ChatListResponse,
  DocumentSourcePreview,
  MessageListResponse,
  SendMessageResponse,
} from '@/types/chat'

export async function listWorkspaceChats(
  workspaceId: string,
  limit = 30,
  offset = 0,
  signal?: AbortSignal,
): Promise<ChatListResponse> {
  try {
    const response = await apiClient.get<ChatListResponse>('/api/v1/chats', {
      params: { workspace_id: workspaceId, limit, offset },
      signal,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function createChat(
  workspaceId: string,
  title?: string,
  documentIds?: string[] | null,
): Promise<ChatItem> {
  try {
    const response = await apiClient.post<ChatItem>('/api/v1/chats', {
      workspace_id: workspaceId,
      title: title ?? null,
      document_ids: documentIds ?? null,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function updateChat(
  chatId: string,
  payload: { title?: string | null; document_ids?: string[] | null },
): Promise<ChatItem> {
  try {
    const response = await apiClient.patch<ChatItem>(`/api/v1/chats/${chatId}`, payload)
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function deleteChat(chatId: string): Promise<void> {
  try {
    await apiClient.delete(`/api/v1/chats/${chatId}`)
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function listChatMessages(
  chatId: string,
  limit = 50,
  offset = 0,
  signal?: AbortSignal,
): Promise<MessageListResponse> {
  try {
    const response = await apiClient.get<MessageListResponse>(`/api/v1/chats/${chatId}/messages`, {
      params: { limit, offset },
      signal,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function sendChatMessage(
  chatId: string,
  content: string,
  documentIds?: string[] | null,
  topK?: number,
): Promise<SendMessageResponse> {
  try {
    const response = await apiClient.post<SendMessageResponse>(
      `/api/v1/chats/${chatId}/messages`,
      {
        content,
        document_ids: documentIds ?? null,
        top_k: topK ?? null,
      },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function previewCitationSource(
  documentId: string,
  chunkId?: string | null,
): Promise<DocumentSourcePreview> {
  try {
    const response = await apiClient.get<DocumentSourcePreview>(
      `/api/v1/documents/${documentId}/preview`,
      {
        params: chunkId ? { chunk_id: chunkId } : undefined,
      },
    )
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
