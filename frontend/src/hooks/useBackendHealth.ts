import { useCallback, useEffect, useState } from 'react'

import { checkBackendHealth } from '@/services/healthService'
import type { ApiError } from '@/types/api'
import type { HealthStatusResponse } from '@/types/health'

export type HealthCheckState = 'idle' | 'loading' | 'connected' | 'error'

interface UseBackendHealthResult {
  state: HealthCheckState
  data: HealthStatusResponse | null
  error: ApiError | null
  refresh: () => void
}

/** Manage backend `/health` polling/checking with loading and error states. */
export function useBackendHealth(): UseBackendHealthResult {
  const [state, setState] = useState<HealthCheckState>('loading')
  const [data, setData] = useState<HealthStatusResponse | null>(null)
  const [error, setError] = useState<ApiError | null>(null)
  const [triggerCount, setTriggerCount] = useState(0)

  const refresh = useCallback(() => {
    setTriggerCount((prev) => prev + 1)
  }, [])

  useEffect(() => {
    const controller = new AbortController()

    async function runCheck() {
      setState('loading')
      setError(null)
      try {
        const result = await checkBackendHealth(controller.signal)
        if (!controller.signal.aborted) {
          setData(result)
          setState('connected')
        }
      } catch (err) {
        if (controller.signal.aborted) return
        setData(null)
        setError(err as ApiError)
        setState('error')
      }
    }

    void runCheck()
    return () => controller.abort()
  }, [triggerCount])

  return { state, data, error, refresh }
}
