import {
  apiClient,
  executeSingleFlightRefresh,
  normalizeApiError,
} from '@/services/apiClient'
import type {
  AuthResponse,
  LoginRequest,
  LogoutResponse,
  RegisterRequest,
  User,
} from '@/types/auth'

export async function registerUser(payload: RegisterRequest): Promise<User> {
  try {
    const response = await apiClient.post<User>('/api/v1/auth/register', payload)
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function loginUser(payload: LoginRequest): Promise<AuthResponse> {
  try {
    const response = await apiClient.post<AuthResponse>('/api/v1/auth/login', payload, {
      withCredentials: true,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function fetchCurrentUser(): Promise<User> {
  try {
    const response = await apiClient.get<User>('/api/v1/auth/me')
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function refreshAuthToken(): Promise<string> {
  try {
    return await executeSingleFlightRefresh()
  } catch (error) {
    throw normalizeApiError(error)
  }
}

export async function logoutUser(): Promise<LogoutResponse> {
  try {
    const response = await apiClient.post<LogoutResponse>('/api/v1/auth/logout', undefined, {
      withCredentials: true,
    })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
