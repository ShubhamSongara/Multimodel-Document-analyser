import axios, {
  AxiosError,
  type AxiosInstance,
  type InternalAxiosRequestConfig,
} from 'axios'

import type { ApiError, BackendErrorEnvelope } from '@/types/api'
import type { TokenResponse } from '@/types/auth'

const DEFAULT_API_BASE_URL = 'http://localhost:8000'
const AUTH_PUBLIC_PATHS = [
  '/api/v1/auth/login',
  '/api/v1/auth/register',
  '/api/v1/auth/refresh',
]

export function getApiBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL?.trim()
  return configured ? configured.replace(/\/+$/, '') : DEFAULT_API_BASE_URL
}

/** In-memory access token storage (never persisted to localStorage or sessionStorage). */
let inMemoryAccessToken: string | null = null
let activeRefreshPromise: Promise<string> | null = null
let onAuthFailureHandler: (() => void) | null = null

export function getAccessToken(): string | null {
  return inMemoryAccessToken
}

export function setAccessToken(token: string | null): void {
  inMemoryAccessToken = token
}

export function clearAccessToken(): void {
  inMemoryAccessToken = null
}

export function registerAuthFailureHandler(handler: (() => void) | null): void {
  onAuthFailureHandler = handler
}

interface RetryableRequestConfig extends InternalAxiosRequestConfig {
  _retry?: boolean
}

function isAuthEndpointWithoutRefresh(url?: string): boolean {
  if (!url) return false
  return (
    AUTH_PUBLIC_PATHS.some((path) => url.includes(path)) ||
    url.includes('/api/v1/auth/logout')
  )
}

/** Centralized Axios client configured with the backend base URL and credentials. */
export const apiClient: AxiosInstance = axios.create({
  baseURL: getApiBaseUrl(),
  timeout: 10000,
  withCredentials: true,
  headers: {
    Accept: 'application/json',
    'Content-Type': 'application/json',
  },
})

/** Request a new access token using the HttpOnly refresh cookie (single-flight). */
export async function executeSingleFlightRefresh(): Promise<string> {
  if (!activeRefreshPromise) {
    activeRefreshPromise = apiClient
      .post<TokenResponse>('/api/v1/auth/refresh', undefined, {
        withCredentials: true,
      })
      .then((response) => {
        const nextToken = response.data.access_token
        setAccessToken(nextToken)
        return nextToken
      })
      .finally(() => {
        activeRefreshPromise = null
      })
  }
  return activeRefreshPromise
}

apiClient.interceptors.request.use((config) => {
  const token = getAccessToken()
  if (token && !isAuthEndpointWithoutRefresh(config.url)) {
    config.headers.set('Authorization', `Bearer ${token}`)
  }
  return config
})

apiClient.interceptors.response.use(
  (response) => response,
  async (error: unknown) => {
    if (!axios.isAxiosError(error) || !error.config) {
      return Promise.reject(error)
    }

    const originalConfig = error.config as RetryableRequestConfig
    const status = error.response?.status

    if (
      status !== 401 ||
      originalConfig._retry ||
      isAuthEndpointWithoutRefresh(originalConfig.url)
    ) {
      return Promise.reject(error)
    }

    originalConfig._retry = true

    try {
      const nextToken = await executeSingleFlightRefresh()
      originalConfig.headers.set('Authorization', `Bearer ${nextToken}`)
      return apiClient(originalConfig)
    } catch (refreshError) {
      const normalized = normalizeApiError(refreshError)
      // Only clear auth state if the backend rejected the session (not on transient network failure).
      if (!normalized.isNetworkError && (normalized.status === 401 || normalized.status === 403)) {
        clearAccessToken()
        onAuthFailureHandler?.()
      }
      return Promise.reject(refreshError)
    }
  },
)

/** Normalize Axios or unexpected errors into a structured ApiError. */
export function normalizeApiError(error: unknown): ApiError {
  if (axios.isAxiosError(error)) {
    const axiosError = error as AxiosError<BackendErrorEnvelope>

    if (axiosError.code === 'ERR_CANCELED') {
      return {
        code: 'REQUEST_CANCELED',
        message: 'The request was canceled.',
        isNetworkError: false,
      }
    }

    if (!axiosError.response) {
      const isTimeout = axiosError.code === 'ECONNABORTED'
      return {
        code: isTimeout ? 'REQUEST_TIMEOUT' : 'NETWORK_ERROR',
        message: isTimeout
          ? 'The backend request timed out. Please try again.'
          : 'Unable to reach the backend server. Ensure FastAPI is running and CORS is configured.',
        isNetworkError: true,
      }
    }

    const { status, data } = axiosError.response
    const backendError = data?.error

    return {
      code: backendError?.code ?? `HTTP_${status}`,
      message: backendError?.message ?? `Request failed with status ${status}.`,
      status,
      isNetworkError: false,
    }
  }

  return {
    code: 'UNKNOWN_ERROR',
    message: 'An unexpected error occurred while communicating with the backend.',
    isNetworkError: false,
  }
}
