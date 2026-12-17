/** User profile returned by Stage 1.4 backend auth endpoints. */
export interface User {
  id: string
  full_name: string
  email: string
  is_active: boolean
  is_verified: boolean
  created_at: string
  updated_at: string
}

/** Request payload for `POST /api/v1/auth/register`. */
export interface RegisterRequest {
  full_name: string
  email: string
  password: string
}

/** Request payload for `POST /api/v1/auth/login`. */
export interface LoginRequest {
  email: string
  password: string
}

/** Response payload for `POST /api/v1/auth/refresh`. */
export interface TokenResponse {
  access_token: string
  token_type: string
  expires_in: number
}

/** Response payload for `POST /api/v1/auth/login`. */
export interface AuthResponse extends TokenResponse {
  user: User
}

/** Response payload for `POST /api/v1/auth/logout`. */
export interface LogoutResponse {
  message: string
}

export type AuthStatus = 'loading' | 'authenticated' | 'unauthenticated'

export interface AuthContextValue {
  user: User | null
  status: AuthStatus
  isAuthenticated: boolean
  isLoading: boolean
  login: (payload: LoginRequest) => Promise<User>
  register: (payload: RegisterRequest) => Promise<User>
  logout: () => Promise<void>
  refreshSession: () => Promise<string | null>
}
