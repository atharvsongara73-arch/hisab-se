import { AlertCircle, RefreshCw } from 'lucide-react'
import { ApiClientError } from '../types/api'

interface ErrorBoxProps {
  error: ApiClientError | string
  onRetry?: () => void
  onDismiss?: () => void
  retryLabel?: string
}

export function ErrorBox({
  error,
  onRetry,
  onDismiss,
  retryLabel = 'Retry',
}: ErrorBoxProps) {
  const isApiError = error instanceof ApiClientError
  const message = isApiError ? error.message : error
  const code = isApiError ? error.code : null
  const requestId = isApiError ? error.requestId : null

  return (
    <div
      role="alert"
      className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-rose-900 dark:border-rose-500/35 dark:bg-rose-950/40 dark:text-rose-100"
    >
      <div className="flex items-start gap-3">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600 dark:text-rose-400" />
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-2">
            <p className="text-sm font-semibold">Something went wrong</p>
            {code && (
              <span className="rounded bg-rose-100 px-1.5 py-0.5 font-mono text-[11px] font-medium text-rose-800 dark:bg-rose-500/20 dark:text-rose-200">
                {code}
              </span>
            )}
          </div>
          <p className="mt-1 text-sm text-rose-800 dark:text-rose-200/90">
            {message}
          </p>
          {requestId && (
            <p className="mt-1.5 font-mono text-xs text-rose-700/90 dark:text-rose-300/80">
              request_id: {requestId}
            </p>
          )}

          {(onRetry || onDismiss) && (
            <div className="mt-3 flex flex-wrap gap-2">
              {onRetry && (
                <button
                  type="button"
                  onClick={onRetry}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-rose-800 dark:bg-rose-600 dark:hover:bg-rose-500"
                >
                  <RefreshCw className="h-3.5 w-3.5" />
                  {retryLabel}
                </button>
              )}
              {onDismiss && (
                <button
                  type="button"
                  onClick={onDismiss}
                  className="rounded-lg border border-rose-300 bg-white px-3 py-1.5 text-xs font-medium text-rose-800 transition hover:bg-rose-100 dark:border-rose-500/40 dark:bg-transparent dark:text-rose-200 dark:hover:bg-rose-500/15"
                >
                  Dismiss
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
