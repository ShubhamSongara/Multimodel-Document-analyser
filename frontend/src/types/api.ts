/** Standardized frontend representation of API and network errors. */
export interface ApiError {
  code: string
  message: string
  status?: number
  isNetworkError: boolean
}

/** Shape of the backend centralized error envelope (`app/core/exceptions.py`). */
export interface BackendErrorEnvelope {
  error?: {
    code?: string
    message?: string
  }
}
