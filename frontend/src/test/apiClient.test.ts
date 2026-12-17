import { type AxiosResponse, type InternalAxiosRequestConfig } from 'axios'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import {
  apiClient,
  clearAccessToken,
  getAccessToken,
  registerAuthFailureHandler,
  setAccessToken,
} from '@/services/apiClient'

describe('apiClient single-flight refresh interceptor', () => {
  beforeEach(() => {
    clearAccessToken()
    registerAuthFailureHandler(null)
    vi.restoreAllMocks()
  })

  function makeAxiosError(status: number, config: InternalAxiosRequestConfig) {
    return {
      isAxiosError: true,
      config,
      response: {
        status,
        data: { error: { code: 'AUTHENTICATION_ERROR', message: 'Expired' } },
        statusText: 'Unauthorized',
        headers: {},
        config,
      },
    }
  }

  it('triggers only one refresh call for multiple simultaneous 401 responses and retries each once', async () => {
    setAccessToken('expired-token')
    let refreshCount = 0

    apiClient.defaults.adapter = async (config) => {
      if (config.url === '/api/v1/auth/refresh') {
        refreshCount += 1
        await new Promise((r) => setTimeout(r, 20))
        return {
          status: 200,
          statusText: 'OK',
          headers: {},
          config,
          data: { access_token: 'rotated-token', token_type: 'bearer', expires_in: 900 },
        } satisfies AxiosResponse
      }

      if (config.headers.get('Authorization') === 'Bearer expired-token') {
        throw makeAxiosError(401, config)
      }

      return {
        status: 200,
        statusText: 'OK',
        headers: {},
        config,
        data: { ok: true, auth: config.headers.get('Authorization') },
      } satisfies AxiosResponse
    }

    const [res1, res2] = await Promise.all([
      apiClient.get('/api/v1/auth/me'),
      apiClient.get('/api/v1/protected-resource'),
    ])

    expect(refreshCount).toBe(1)
    expect(getAccessToken()).toBe('rotated-token')
    expect(res1.data.auth).toBe('Bearer rotated-token')
    expect(res2.data.auth).toBe('Bearer rotated-token')
  })

  it('clears auth state on failed refresh (401) and never retries indefinitely', async () => {
    setAccessToken('expired-token')
    const onAuthFailure = vi.fn()
    registerAuthFailureHandler(onAuthFailure)

    let protectedCalls = 0

    apiClient.defaults.adapter = async (config) => {
      if (config.url === '/api/v1/auth/refresh') {
        throw makeAxiosError(401, config)
      }
      protectedCalls += 1
      throw makeAxiosError(401, config)
    }

    await expect(apiClient.get('/api/v1/auth/me')).rejects.toBeDefined()

    expect(protectedCalls).toBe(1)
    expect(getAccessToken()).toBeNull()
    expect(onAuthFailure).toHaveBeenCalledTimes(1)
  })
})
