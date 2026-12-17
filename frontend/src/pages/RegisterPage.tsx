import { useId, useState, type FormEvent } from 'react'
import { Eye, EyeOff, UserPlus } from 'lucide-react'
import { Link, useNavigate } from 'react-router-dom'

import { ErrorMessage } from '@/components/common/ErrorMessage'
import { LoadingSpinner } from '@/components/common/LoadingSpinner'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Input } from '@/components/ui/input'
import { Label } from '@/components/ui/label'
import { useAuth } from '@/context/AuthContext'
import type { ApiError } from '@/types/api'

interface RegisterFieldErrors {
  fullName?: string
  email?: string
  password?: string
  confirmPassword?: string
}

const EMAIL_PATTERN = /^[^\s@]+@[^\s@]+\.[^\s@]+$/
const MIN_PASSWORD_LENGTH = 8
const MAX_PASSWORD_LENGTH = 128

export function RegisterPage() {
  const { register } = useAuth()
  const navigate = useNavigate()

  const fullNameId = useId()
  const emailId = useId()
  const passwordId = useId()
  const confirmPasswordId = useId()

  const fullNameErrorId = useId()
  const emailErrorId = useId()
  const passwordErrorId = useId()
  const passwordHintId = useId()
  const confirmPasswordErrorId = useId()

  const [fullName, setFullName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
  const [showConfirmPassword, setShowConfirmPassword] = useState(false)
  const [fieldErrors, setFieldErrors] = useState<RegisterFieldErrors>({})
  const [apiError, setApiError] = useState<ApiError | null>(null)
  const [isSubmitting, setIsSubmitting] = useState(false)

  function validate(): RegisterFieldErrors {
    const errors: RegisterFieldErrors = {}
    const normalizedName = fullName.trim().replace(/\s+/g, ' ')
    const trimmedEmail = email.trim()

    if (!normalizedName) {
      errors.fullName = 'Full name is required.'
    } else if (normalizedName.length < 2) {
      errors.fullName = 'Full name must be at least 2 characters.'
    } else if (normalizedName.length > 120) {
      errors.fullName = 'Full name must be 120 characters or fewer.'
    }

    if (!trimmedEmail) {
      errors.email = 'Email address is required.'
    } else if (!EMAIL_PATTERN.test(trimmedEmail)) {
      errors.email = 'Enter a valid email address.'
    }

    if (!password) {
      errors.password = 'Password is required.'
    } else if (password.length < MIN_PASSWORD_LENGTH) {
      errors.password = `Password must be at least ${MIN_PASSWORD_LENGTH} characters.`
    } else if (password.length > MAX_PASSWORD_LENGTH) {
      errors.password = `Password must be ${MAX_PASSWORD_LENGTH} characters or fewer.`
    }

    if (!confirmPassword) {
      errors.confirmPassword = 'Please confirm your password.'
    } else if (confirmPassword !== password) {
      errors.confirmPassword = 'Passwords do not match.'
    }

    return errors
  }

  async function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (isSubmitting) return

    setApiError(null)
    const errors = validate()
    setFieldErrors(errors)
    if (Object.keys(errors).length > 0) {
      return
    }

    setIsSubmitting(true)
    try {
      await register({
        full_name: fullName.trim().replace(/\s+/g, ' '),
        email: email.trim(),
        password,
      })
      navigate('/login', {
        replace: true,
        state: {
          registeredMessage: 'Account created successfully. Please sign in to continue.',
        },
      })
    } catch (error) {
      setApiError(error as ApiError)
    } finally {
      setIsSubmitting(false)
    }
  }

  return (
    <div className="mx-auto max-w-md py-6 sm:py-10">
      <Card>
        <CardHeader className="space-y-1">
          <CardTitle className="text-2xl">Create account</CardTitle>
          <CardDescription>
            Register for Multimodal RAG Based Document Analyser.
          </CardDescription>
        </CardHeader>

        <CardContent className="space-y-4">
          {apiError ? (
            <ErrorMessage
              title="Registration failed"
              message={apiError.message}
              code={apiError.code}
            />
          ) : null}

          <form onSubmit={handleSubmit} noValidate className="space-y-4">
            <div className="space-y-1.5">
              <Label htmlFor={fullNameId}>
                Full name <span aria-hidden="true">*</span>
              </Label>
              <Input
                id={fullNameId}
                name="full_name"
                type="text"
                autoComplete="name"
                placeholder="Jane Doe"
                value={fullName}
                onChange={(e) => {
                  setFullName(e.target.value)
                  if (fieldErrors.fullName) {
                    setFieldErrors((prev) => ({ ...prev, fullName: undefined }))
                  }
                }}
                aria-invalid={Boolean(fieldErrors.fullName)}
                aria-describedby={fieldErrors.fullName ? fullNameErrorId : undefined}
                required
              />
              {fieldErrors.fullName ? (
                <p id={fullNameErrorId} role="alert" className="text-xs text-red-600">
                  {fieldErrors.fullName}
                </p>
              ) : null}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={emailId}>
                Email address <span aria-hidden="true">*</span>
              </Label>
              <Input
                id={emailId}
                name="email"
                type="email"
                autoComplete="username"
                spellCheck={false}
                autoCapitalize="none"
                placeholder="you@example.com"
                value={email}
                onChange={(e) => {
                  setEmail(e.target.value)
                  if (fieldErrors.email) {
                    setFieldErrors((prev) => ({ ...prev, email: undefined }))
                  }
                }}
                aria-invalid={Boolean(fieldErrors.email)}
                aria-describedby={fieldErrors.email ? emailErrorId : undefined}
                required
              />
              {fieldErrors.email ? (
                <p id={emailErrorId} role="alert" className="text-xs text-red-600">
                  {fieldErrors.email}
                </p>
              ) : null}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={passwordId}>
                Password <span aria-hidden="true">*</span>
              </Label>
              <div className="relative">
                <Input
                  id={passwordId}
                  name="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Create a strong password"
                  className="pr-10"
                  value={password}
                  onChange={(e) => {
                    setPassword(e.target.value)
                    if (fieldErrors.password) {
                      setFieldErrors((prev) => ({ ...prev, password: undefined }))
                    }
                  }}
                  aria-invalid={Boolean(fieldErrors.password)}
                  aria-describedby={
                    fieldErrors.password ? `${passwordHintId} ${passwordErrorId}` : passwordHintId
                  }
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((prev) => !prev)}
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                  aria-pressed={showPassword}
                  className="absolute inset-y-0 right-0 flex items-center px-3 text-muted-foreground hover:text-foreground"
                >
                  {showPassword ? (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  )}
                </button>
              </div>
              <p id={passwordHintId} className="text-xs text-muted-foreground">
                Must be 8–128 characters.
              </p>
              {fieldErrors.password ? (
                <p id={passwordErrorId} role="alert" className="text-xs text-red-600">
                  {fieldErrors.password}
                </p>
              ) : null}
            </div>

            <div className="space-y-1.5">
              <Label htmlFor={confirmPasswordId}>
                Confirm password <span aria-hidden="true">*</span>
              </Label>
              <div className="relative">
                <Input
                  id={confirmPasswordId}
                  name="confirm_password"
                  type={showConfirmPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  placeholder="Re-enter your password"
                  className="pr-10"
                  value={confirmPassword}
                  onChange={(e) => {
                    setConfirmPassword(e.target.value)
                    if (fieldErrors.confirmPassword) {
                      setFieldErrors((prev) => ({ ...prev, confirmPassword: undefined }))
                    }
                  }}
                  aria-invalid={Boolean(fieldErrors.confirmPassword)}
                  aria-describedby={
                    fieldErrors.confirmPassword ? confirmPasswordErrorId : undefined
                  }
                  required
                />
                <button
                  type="button"
                  onClick={() => setShowConfirmPassword((prev) => !prev)}
                  aria-label={showConfirmPassword ? 'Hide confirm password' : 'Show confirm password'}
                  aria-pressed={showConfirmPassword}
                  className="absolute inset-y-0 right-0 flex items-center px-3 text-muted-foreground hover:text-foreground"
                >
                  {showConfirmPassword ? (
                    <EyeOff className="h-4 w-4" aria-hidden="true" />
                  ) : (
                    <Eye className="h-4 w-4" aria-hidden="true" />
                  )}
                </button>
              </div>
              {fieldErrors.confirmPassword ? (
                <p id={confirmPasswordErrorId} role="alert" className="text-xs text-red-600">
                  {fieldErrors.confirmPassword}
                </p>
              ) : null}
            </div>

            <Button type="submit" className="w-full" disabled={isSubmitting}>
              {isSubmitting ? (
                <LoadingSpinner
                  label="Creating account..."
                  className="text-primary-foreground"
                />
              ) : (
                <>
                  <UserPlus className="h-4 w-4" aria-hidden="true" />
                  <span>Create account</span>
                </>
              )}
            </Button>
          </form>

          <p className="text-center text-sm text-muted-foreground">
            Already have an account?{' '}
            <Link to="/login" className="font-medium text-primary hover:underline">
              Sign in
            </Link>
          </p>
        </CardContent>
      </Card>
    </div>
  )
}
