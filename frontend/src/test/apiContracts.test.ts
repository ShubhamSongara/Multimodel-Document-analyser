import type { AxiosResponse, InternalAxiosRequestConfig } from 'axios'
import { beforeEach, describe, expect, it } from 'vitest'

import { apiClient, clearAccessToken, setAccessToken } from '@/services/apiClient'
import { listWorkspaceDocuments } from '@/services/documentService'
import { createWorkspace, listWorkspaces } from '@/services/workspaceService'

describe('Stage 2.4 — Frontend/Backend API Contract Alignment', () => {
  beforeEach(() => {
    clearAccessToken()
  })

  it('workspaceService sends expected paths, payloads, and auth headers', async () => {
    setAccessToken('jwt-token-123')
    const captured: { method?: string; url?: string; auth?: string; data?: unknown }[] = []

    apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
      captured.push({
        method: config.method?.toUpperCase(),
        url: config.url,
        auth: String(config.headers.get('Authorization') ?? ''),
        data: config.data ? JSON.parse(String(config.data)) : undefined,
      })

      if (config.method === 'post' && config.url === '/api/v1/workspaces') {
        return {
          status: 201,
          statusText: 'Created',
          headers: {},
          config,
          data: {
            id: 'ws-1',
            name: 'Contracts',
            description: 'Legal PDFs',
            user_id: 'user-1',
            created_at: '2026-12-18T00:00:00Z',
            updated_at: '2026-12-18T00:00:00Z',
          },
        } satisfies AxiosResponse
      }

      return {
        status: 200,
        statusText: 'OK',
        headers: {},
        config,
        data: [],
      } satisfies AxiosResponse
    }

    await listWorkspaces()
    const created = await createWorkspace({ name: 'Contracts', description: 'Legal PDFs' })

    expect(captured[0]).toEqual({
      method: 'GET',
      url: '/api/v1/workspaces',
      auth: 'Bearer jwt-token-123',
      data: undefined,
    })
    expect(captured[1]).toEqual({
      method: 'POST',
      url: '/api/v1/workspaces',
      auth: 'Bearer jwt-token-123',
      data: { name: 'Contracts', description: 'Legal PDFs' },
    })
    expect(created.id).toBe('ws-1')
  })

  it('documentService calls GET /api/v1/workspaces/{id}/documents and normalizes 404', async () => {
    setAccessToken('jwt-token-123')

    apiClient.defaults.adapter = async (config: InternalAxiosRequestConfig) => {
      if (config.url === '/api/v1/workspaces/ws-1/documents') {
        return {
          status: 200,
          statusText: 'OK',
          headers: {},
          config,
          data: [
            {
              id: 'doc-1',
              workspace_id: 'ws-1',
              user_id: 'user-1',
              original_filename: 'summary.pdf',
              stored_filename: null,
              file_extension: 'pdf',
              mime_type: 'application/pdf',
              file_size_bytes: 1024,
              storage_path: null,
              checksum: null,
              status: 'UPLOADED',
              created_at: '2026-12-18T00:00:00Z',
              updated_at: '2026-12-18T00:00:00Z',
            },
          ],
        } satisfies AxiosResponse
      }

      throw {
        isAxiosError: true,
        config,
        response: {
          status: 404,
          statusText: 'Not Found',
          headers: {},
          config,
          data: { error: { code: 'RESOURCE_NOT_FOUND', message: 'Workspace not found.' } },
        },
      }
    }

    const docs = await listWorkspaceDocuments('ws-1')
    expect(docs).toHaveLength(1)
    expect(docs[0].original_filename).toBe('summary.pdf')

    await expect(listWorkspaceDocuments('missing-ws')).rejects.toMatchObject({
      code: 'RESOURCE_NOT_FOUND',
      message: 'Workspace not found.',
      status: 404,
      isNetworkError: false,
    })
  })
})
