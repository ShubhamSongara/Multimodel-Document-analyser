import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  type ReactNode,
} from 'react'

import {
  clearAccessToken,
  registerAuthFailureHandler,
  setAccessToken,
} from '@/services/apiClient'
import {
  fetchCurrentUser,
  loginUser,
  logoutUser,
  refreshAuthToken,
  registerUser,
} from '@/services/authService'
import type { ApiError } from '@/types/api'
import type {
  AuthContextValue,
  AuthStatus,
  LoginRequest,
  RegisterRequest,
  User,
} from '@/types/auth'

const AuthContext = createContext<AuthContextValue | undefined>(undefined)

interface AuthProviderProps {
  children: ReactNode
}

export function AuthProvider({ children }: AuthProviderProps) {
  const [user, setUser] = useState<User | null>(null)
  const [status, setStatus] = useState<AuthStatus>('loading')

  const clearAuthState = useCallback(() => {
    clearAccessToken()
    setUser(null)
    setStatus('unauthenticated')
  }, [])

  useEffect(() => {
    registerAuthFailureHandler(clearAuthState)
    return () => registerAuthFailureHandler(null)
  }, [clearAuthState])

  useEffect(() => {
    let active = true

    async function initializeSession() {
      try {
        await refreshAuthToken()
        const currentUser = await fetchCurrentUser()
        if (active) {
          setUser(currentUser)
          setStatus('authenticated')
        }
      } catch {
        if (active) {
          clearAuthState()
        }
      }
    }

    void initializeSession()
    return () => {
      active = false
    }
  }, [clearAuthState])

  const login = useCallback(async (payload: LoginRequest): Promise<User> => {
    const authResponse = await loginUser(payload)
    setAccessToken(authResponse.access_token)
    try {
      const verifiedUser = await fetchCurrentUser()
      setUser(verifiedUser)
      setStatus('authenticated')
      return verifiedUser
    } catch (error) {
      clearAuthState()
      throw error
    }
  }, [clearAuthState])

  const register = useCallback(async (payload: RegisterRequest): Promise<User> => {
    return registerUser(payload)
  }, [])

  const logout = useCallback(async (): Promise<void> => {
    try {
      await logoutUser()
    } finally {
      clearAuthState()
    }
  }, [clearAuthState])

  const refreshSession = useCallback(async (): Promise<string | null> => {
    try {
      const nextToken = await refreshAuthToken()
      return nextToken
    } catch (error) {
      const apiError = error as ApiError
      if (!apiError.isNetworkError) {
        clearAuthState()
      }
      return null
    }
  }, [clearAuthState])

  const value = useMemo<AuthContextValue>(
    () => ({
      user,
      status,
      isAuthenticated: status === 'authenticated',
      isLoading: status === 'loading',
      login,
      register,
      logout,
      refreshSession,
    }),
    [user, status, login, register, logout, refreshSession],
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth(): AuthContextValue {
  const context = useContext(AuthContext)
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider.')
  }
  return context
}
