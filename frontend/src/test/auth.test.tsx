import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { AuthProvider } from '@/context/AuthContext'
import { WorkspaceProvider } from '@/context/WorkspaceContext'
import { AppRoutes } from '@/routes/AppRouter'
import { clearAccessToken, getAccessToken } from '@/services/apiClient'
import * as authService from '@/services/authService'
import type { ApiError } from '@/types/api'
import type { User } from '@/types/auth'

vi.mock('@/services/healthService', () => ({
  checkBackendHealth: vi.fn().mockResolvedValue({ status: 'ok' }),
}))

vi.mock('@/services/workspaceService', () => ({
  listWorkspaces: vi.fn().mockResolvedValue([]),
  createWorkspace: vi.fn(),
}))

const mockUser: User = {
  id: '11111111-1111-1111-1111-111111111111',
  full_name: 'Jane Doe',
  email: 'jane@example.com',
  is_active: true,
  is_verified: false,
  created_at: '2026-12-17T00:00:00Z',
  updated_at: '2026-12-17T00:00:00Z',
}

function renderWithRouter(initialRoute = '/login') {
  return render(
    <MemoryRouter initialEntries={[initialRoute]}>
      <AuthProvider>
        <WorkspaceProvider>
          <AppRoutes />
        </WorkspaceProvider>
      </AuthProvider>
    </MemoryRouter>,
  )
}

describe('Frontend Authentication Flows', () => {
  beforeEach(() => {
    clearAccessToken()
    vi.restoreAllMocks()
  })

  it('redirects unauthenticated user from /dashboard to /login after failed session restore', async () => {
    vi.spyOn(authService, 'refreshAuthToken').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'Missing refresh token.',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)

    renderWithRouter('/dashboard')

    expect(screen.getByText(/verifying your session/i)).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })
    expect(screen.queryByText(/account profile/i)).not.toBeInTheDocument()
  })

  it('restores session on reload and redirects authenticated user away from /login', async () => {
    vi.spyOn(authService, 'refreshAuthToken').mockResolvedValue('restored-access-token')
    vi.spyOn(authService, 'fetchCurrentUser').mockResolvedValue(mockUser)

    renderWithRouter('/login')

    await waitFor(() => {
      expect(screen.getByText(/welcome, jane doe/i)).toBeInTheDocument()
    })
    expect(screen.getAllByText('jane@example.com').length).toBeGreaterThan(0)
  })

  it('validates empty login form and handles successful login', async () => {
    const user = userEvent.setup()
    vi.spyOn(authService, 'refreshAuthToken').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'No cookie',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)

    const loginSpy = vi.spyOn(authService, 'loginUser').mockImplementation(
      () =>
        new Promise((resolve) => {
          setTimeout(() => {
            resolve({
              access_token: 'fresh-jwt-token',
              token_type: 'bearer',
              expires_in: 900,
              user: mockUser,
            })
          }, 50)
        }),
    )
    vi.spyOn(authService, 'fetchCurrentUser').mockResolvedValue(mockUser)

    renderWithRouter('/login')
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })

    // Empty submission shows field errors
    await user.click(screen.getByRole('button', { name: /sign in/i }))
    expect(screen.getByText(/email address is required/i)).toBeInTheDocument()
    expect(screen.getByText(/password is required/i)).toBeInTheDocument()
    expect(loginSpy).not.toHaveBeenCalled()

    // Valid submission shows loading state and navigates to dashboard
    await user.type(screen.getByLabelText(/email address/i), 'jane@example.com')
    await user.type(screen.getByLabelText(/^password/i), 'StrongPass123!')
    await user.click(screen.getByRole('button', { name: /sign in/i }))

    expect(screen.getByText(/signing in/i)).toBeInTheDocument()

    await waitFor(() => {
      expect(screen.getByText(/welcome, jane doe/i)).toBeInTheDocument()
    })
    expect(getAccessToken()).toBe('fresh-jwt-token')
  })

  it('displays API error message on invalid login credentials', async () => {
    const user = userEvent.setup()
    vi.spyOn(authService, 'refreshAuthToken').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'No cookie',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)
    vi.spyOn(authService, 'loginUser').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'Invalid email or password.',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)

    renderWithRouter('/login')
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })

    await user.type(screen.getByLabelText(/email address/i), 'jane@example.com')
    await user.type(screen.getByLabelText(/^password/i), 'WrongPass123!')
    await user.click(screen.getByRole('button', { name: /sign in/i }))

    await waitFor(() => {
      expect(screen.getByText('Invalid email or password.')).toBeInTheDocument()
    })
  })

  it('validates registration form, handles duplicate email, and redirects on success', async () => {
    const user = userEvent.setup()
    vi.spyOn(authService, 'refreshAuthToken').mockRejectedValue({
      code: 'AUTHENTICATION_ERROR',
      message: 'No cookie',
      status: 401,
      isNetworkError: false,
    } satisfies ApiError)

    const registerSpy = vi
      .spyOn(authService, 'registerUser')
      .mockRejectedValueOnce({
        code: 'CONFLICT_ERROR',
        message: 'An account with this email already exists.',
        status: 409,
        isNetworkError: false,
      } satisfies ApiError)
      .mockResolvedValueOnce(mockUser)

    renderWithRouter('/register')
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /create account/i })).toBeInTheDocument()
    })

    // Mismatched passwords & invalid email
    await user.type(screen.getByLabelText(/full name/i), 'Jane Doe')
    await user.type(screen.getByLabelText(/email address/i), 'bad-email')
    await user.type(screen.getByLabelText(/^password/i), 'StrongPass123!')
    await user.type(screen.getByLabelText(/^confirm password/i), 'DifferentPass!')
    await user.click(screen.getByRole('button', { name: /create account/i }))

    expect(screen.getByText(/enter a valid email address/i)).toBeInTheDocument()
    expect(screen.getByText(/passwords do not match/i)).toBeInTheDocument()
    expect(registerSpy).not.toHaveBeenCalled()

    // Fix inputs -> first API call returns 409 duplicate email
    await user.clear(screen.getByLabelText(/email address/i))
    await user.type(screen.getByLabelText(/email address/i), 'jane@example.com')
    await user.clear(screen.getByLabelText(/^confirm password/i))
    await user.type(screen.getByLabelText(/^confirm password/i), 'StrongPass123!')
    await user.click(screen.getByRole('button', { name: /create account/i }))

    await waitFor(() => {
      expect(screen.getByText('An account with this email already exists.')).toBeInTheDocument()
    })

    // Second submission succeeds -> redirects to /login with success banner
    await user.click(screen.getByRole('button', { name: /create account/i }))
    await waitFor(() => {
      expect(
        screen.getByText(/account created successfully\. please sign in to continue\./i),
      ).toBeInTheDocument()
    })
  })

  it('logs out user, clears in-memory token, and redirects to /login', async () => {
    const user = userEvent.setup()
    vi.spyOn(authService, 'refreshAuthToken').mockResolvedValue('active-access-token')
    vi.spyOn(authService, 'fetchCurrentUser').mockResolvedValue(mockUser)
    const logoutSpy = vi
      .spyOn(authService, 'logoutUser')
      .mockResolvedValue({ message: 'Logged out successfully.' })

    renderWithRouter('/dashboard')
    await waitFor(() => {
      expect(screen.getByText(/welcome, jane doe/i)).toBeInTheDocument()
    })

    const logoutButtons = screen.getAllByRole('button', { name: /logout/i })
    await user.click(logoutButtons[0])

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /sign in/i })).toBeInTheDocument()
    })
    expect(logoutSpy).toHaveBeenCalledTimes(1)
    expect(getAccessToken()).toBeNull()
  })
})
