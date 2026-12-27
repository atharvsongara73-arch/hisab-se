import {
  ApiClientError,
  type ApproveResponse,
  type CampaignCreateRequest,
  type CampaignPlan,
  type CampaignResponse,
  type CampaignResultsResponse,
  type ChatRequest,
  type ChatResponse,
  type CreatorListResponse,
  type CreatorQueryParams,
  type ErrorResponse,
  type HealthResponse,
  type PlanRequest,
} from '../types/api'
import {
  TIMEOUT_APPROVE_MS,
  TIMEOUT_CHAT_MS,
  TIMEOUT_CREATE_MS,
  TIMEOUT_HEALTH_MS,
  TIMEOUT_PLAN_MS,
  TIMEOUT_RESULTS_MS,
} from '../lib/constants'

function getBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL?.trim()
  const base = configured && configured.length > 0 ? configured : 'http://localhost:8000'
  return base.replace(/\/+$/, '')
}

function isErrorEnvelope(value: unknown): value is ErrorResponse {
  if (typeof value !== 'object' || value === null) return false
  const maybeError = (value as Record<string, unknown>).error
  if (typeof maybeError !== 'object' || maybeError === null) return false
  const detail = maybeError as Record<string, unknown>
  return typeof detail.code === 'string' && typeof detail.message === 'string'
}

interface RequestOptions {
  method?: 'GET' | 'POST'
  body?: unknown
  timeoutMs: number
  signal?: AbortSignal
}

async function request<T>(path: string, options: RequestOptions): Promise<T> {
  const url = `${getBaseUrl()}${path}`
  const controller = new AbortController()
  let timedOut = false

  const timer = window.setTimeout(() => {
    timedOut = true
    controller.abort()
  }, options.timeoutMs)

  const forwardAbort = () => controller.abort()
  if (options.signal) {
    if (options.signal.aborted) {
      window.clearTimeout(timer)
      throw new ApiClientError({
        status: 0,
        code: 'REQUEST_ABORTED',
        message: 'The request was cancelled.',
      })
    }
    options.signal.addEventListener('abort', forwardAbort, { once: true })
  }

  try {
    const headers: Record<string, string> = {
      Accept: 'application/json',
    }
    if (options.body !== undefined) {
      headers['Content-Type'] = 'application/json'
    }

    const response = await fetch(url, {
      method: options.method ?? 'GET',
      headers,
      body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
      signal: controller.signal,
    })

    const headerRequestId = response.headers.get('X-Request-ID')
    let payload: unknown = null
    const contentType = response.headers.get('Content-Type') ?? ''

    if (contentType.includes('application/json')) {
      try {
        payload = await response.json()
      } catch {
        payload = null
      }
    } else {
      const text = await response.text()
      payload = text.length > 0 ? text : null
    }

    if (!response.ok) {
      if (isErrorEnvelope(payload)) {
        throw new ApiClientError({
          status: response.status,
          code: payload.error.code,
          message: payload.error.message,
          details: payload.error.details ?? null,
          requestId: payload.error.request_id ?? headerRequestId,
        })
      }

      throw new ApiClientError({
        status: response.status,
        code: `HTTP_${response.status}`,
        message:
          typeof payload === 'string' && payload.length > 0
            ? payload
            : `Request failed with HTTP status ${response.status}.`,
        requestId: headerRequestId,
      })
    }

    return payload as T
  } catch (err) {
    if (err instanceof ApiClientError) {
      throw err
    }

    if (timedOut) {
      throw new ApiClientError({
        status: 0,
        code: 'TIMEOUT',
        message: `The server did not respond within ${Math.round(options.timeoutMs / 1000)} seconds.`,
        isTimeout: true,
      })
    }

    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new ApiClientError({
        status: 0,
        code: 'REQUEST_ABORTED',
        message: 'The request was cancelled.',
      })
    }

    throw new ApiClientError({
      status: 0,
      code: 'NETWORK_ERROR',
      message:
        err instanceof Error && err.message
          ? `Could not reach the server (${err.message}).`
          : 'Could not reach the server.',
      isNetworkError: true,
    })
  } finally {
    window.clearTimeout(timer)
    if (options.signal) {
      options.signal.removeEventListener('abort', forwardAbort)
    }
  }
}

function buildCreatorQuery(params?: CreatorQueryParams): string {
  if (!params) return ''
  const search = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) {
    if (value !== undefined && value !== null && value !== '') {
      search.set(key, String(value))
    }
  }
  const query = search.toString()
  return query ? `?${query}` : ''
}

export const realApiClient = {
  getApiBaseUrl: getBaseUrl,

  getHealth(signal?: AbortSignal): Promise<HealthResponse> {
    return request<HealthResponse>('/api/health', {
      method: 'GET',
      timeoutMs: TIMEOUT_HEALTH_MS,
      signal,
    })
  },

  getCreators(params?: CreatorQueryParams, signal?: AbortSignal): Promise<CreatorListResponse> {
    return request<CreatorListResponse>(`/api/creators${buildCreatorQuery(params)}`, {
      method: 'GET',
      timeoutMs: TIMEOUT_HEALTH_MS,
      signal,
    })
  },

  createCampaign(
    body: CampaignCreateRequest,
    signal?: AbortSignal,
  ): Promise<CampaignResponse> {
    return request<CampaignResponse>('/api/campaigns', {
      method: 'POST',
      body,
      timeoutMs: TIMEOUT_CREATE_MS,
      signal,
    })
  },

  getCampaign(campaignId: string, signal?: AbortSignal): Promise<CampaignResponse> {
    return request<CampaignResponse>(`/api/campaigns/${encodeURIComponent(campaignId)}`, {
      method: 'GET',
      timeoutMs: TIMEOUT_RESULTS_MS,
      signal,
    })
  },

  generatePlan(
    campaignId: string,
    body?: PlanRequest,
    signal?: AbortSignal,
  ): Promise<CampaignPlan> {
    return request<CampaignPlan>(`/api/campaigns/${encodeURIComponent(campaignId)}/plan`, {
      method: 'POST',
      body: body ?? {},
      timeoutMs: TIMEOUT_PLAN_MS,
      signal,
    })
  },

  getResults(campaignId: string, signal?: AbortSignal): Promise<CampaignResultsResponse> {
    return request<CampaignResultsResponse>(
      `/api/campaigns/${encodeURIComponent(campaignId)}/results`,
      {
        method: 'GET',
        timeoutMs: TIMEOUT_RESULTS_MS,
        signal,
      },
    )
  },

  sendChat(
    campaignId: string,
    body: ChatRequest,
    signal?: AbortSignal,
  ): Promise<ChatResponse> {
    return request<ChatResponse>(`/api/campaigns/${encodeURIComponent(campaignId)}/chat`, {
      method: 'POST',
      body,
      timeoutMs: TIMEOUT_CHAT_MS,
      signal,
    })
  },

  approvePlan(campaignId: string, signal?: AbortSignal): Promise<ApproveResponse> {
    return request<ApproveResponse>(`/api/campaigns/${encodeURIComponent(campaignId)}/approve`, {
      method: 'POST',
      timeoutMs: TIMEOUT_APPROVE_MS,
      signal,
    })
  },
}
