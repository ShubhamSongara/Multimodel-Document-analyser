import { apiClient, normalizeApiError } from '@/services/apiClient'
import type { HealthStatusResponse } from '@/types/health'

/** Query the FastAPI `GET /health` endpoint to verify backend reachability. */
export async function checkBackendHealth(signal?: AbortSignal): Promise<HealthStatusResponse> {
  try {
    const response = await apiClient.get<HealthStatusResponse>('/health', { signal })
    return response.data
  } catch (error) {
    throw normalizeApiError(error)
  }
}
