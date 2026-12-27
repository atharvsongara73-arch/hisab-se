import { useEffect, useRef, type FormEvent } from 'react'
import { Loader2, MessageSquare, Send } from 'lucide-react'
import type { ApiClientError, ChatMessage } from '../types/api'
import { formatTimestamp } from '../lib/format'
import { LlmBadge } from '../components/Badges'
import { ErrorBox } from '../components/ErrorBox'

interface ChatPanelProps {
  messages: ChatMessage[]
  messageLlmUsed: Record<string, boolean>
  draftInput: string
  hasPlan: boolean
  isSending: boolean
  error: ApiClientError | null
  rejectedCreatorName: string | null
  selectedCreatorName: string | null
  onDraftChange: (value: string) => void
  onSend: (message: string) => void
  onRetry: () => void
  onDismissError: () => void
}

export function ChatPanel({
  messages,
  messageLlmUsed,
  draftInput,
  hasPlan,
  isSending,
  error,
  rejectedCreatorName,
  selectedCreatorName,
  onDraftChange,
  onSend,
  onRetry,
  onDismissError,
}: ChatPanelProps) {
  const listEndRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    if (messages.length > 0 || isSending) {
      listEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
    }
  }, [messages.length, isSending])

  const quickChips: string[] = [
    'Cut the budget to Rs 6,00,000',
    'Which creators are riskiest?',
    'Max posts per creator = 2',
  ]
  if (rejectedCreatorName) {
    quickChips.push(`Why not ${rejectedCreatorName}?`)
  }
  if (selectedCreatorName) {
    quickChips.push(`Remove ${selectedCreatorName}`)
  }

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    const cleaned = draftInput.trim()
    if (!cleaned || !hasPlan || isSending) return
    onSend(cleaned)
  }

  return (
    <aside
      aria-label="Refine plan with chat"
      className="flex flex-col rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900 lg:sticky lg:top-6 lg:max-h-[calc(100vh-3rem)]"
    >
      <div className="border-b border-slate-100 px-4 py-3.5 dark:border-slate-800">
        <div className="flex items-center gap-2">
          <MessageSquare className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
          <h2 className="text-sm font-semibold text-slate-900 dark:text-slate-100">
            Refine Plan
          </h2>
        </div>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
          Ask questions or change budget, limits, and creators in plain language.
        </p>
      </div>

      {/* Messages */}
      <div className="min-h-[180px] flex-1 space-y-3 overflow-y-auto px-4 py-4 lg:max-h-[420px]">
        {!hasPlan ? (
          <p className="rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
            Generate a plan first to start questioning or adjusting it here.
          </p>
        ) : messages.length === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-200 p-4 text-center text-xs text-slate-500 dark:border-slate-700 dark:text-slate-400">
            Ask a follow-up question or pick one of the quick actions below.
          </p>
        ) : (
          messages.map((msg) => {
            const isUser = msg.role === 'user'
            const knownLlmUsed = messageLlmUsed[msg.id]
            return (
              <div
                key={msg.id}
                className={`flex flex-col ${isUser ? 'items-end' : 'items-start'}`}
              >
                <div
                  className={`max-w-[90%] rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed ${
                    isUser
                      ? 'bg-indigo-600 text-white dark:bg-indigo-500'
                      : 'border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-700 dark:bg-slate-800/80 dark:text-slate-100'
                  }`}
                >
                  {msg.message}
                </div>
                <div className="mt-1 flex flex-wrap items-center gap-1.5 px-1 text-[10px] text-slate-400">
                  <span>{formatTimestamp(msg.created_at)}</span>
                  {msg.is_mock && (
                    <span className="rounded bg-amber-100 px-1 py-0.5 font-semibold uppercase text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                      mock
                    </span>
                  )}
                  {!isUser && knownLlmUsed !== undefined && (
                    <LlmBadge llmUsed={knownLlmUsed} />
                  )}
                </div>
              </div>
            )
          })
        )}

        {isSending && (
          <div className="flex items-center gap-2 text-xs text-slate-500 dark:text-slate-400">
            <Loader2 className="h-3.5 w-3.5 animate-spin text-indigo-600 dark:text-indigo-400" />
            Updating plan… (timeout: 60 s)
          </div>
        )}

        {error && (
          <ErrorBox
            error={error}
            onRetry={onRetry}
            onDismiss={onDismissError}
            retryLabel="Retry message"
          />
        )}

        <div ref={listEndRef} />
      </div>

      {/* Quick chips + Input */}
      <div className="border-t border-slate-100 px-4 py-3.5 dark:border-slate-800">
        {hasPlan && (
          <div className="mb-3 flex flex-wrap gap-1.5">
            {quickChips.map((chip) => (
              <button
                key={chip}
                type="button"
                disabled={isSending}
                onClick={() => onSend(chip)}
                className="rounded-full border border-slate-200 bg-slate-50 px-2.5 py-1 text-[11px] font-medium text-slate-700 transition hover:border-indigo-300 hover:bg-indigo-50 hover:text-indigo-700 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-500 dark:hover:text-indigo-200"
              >
                {chip}
              </button>
            ))}
          </div>
        )}

        <form onSubmit={handleSubmit} className="flex gap-2">
          <label htmlFor="chat-input" className="sr-only">
            Ask a question or adjust the plan
          </label>
          <input
            id="chat-input"
            type="text"
            value={draftInput}
            onChange={(event) => onDraftChange(event.target.value)}
            disabled={!hasPlan || isSending}
            maxLength={2000}
            placeholder={
              hasPlan
                ? 'Type a change or question…'
                : 'Generate a plan first…'
            }
            className="min-w-0 flex-1 rounded-xl border border-slate-300 bg-white px-3 py-2 text-sm text-slate-900 placeholder-slate-400 outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder-slate-500"
          />
          <button
            type="submit"
            disabled={!hasPlan || isSending || draftInput.trim().length === 0}
            aria-label="Send message"
            className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white transition hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-indigo-500 dark:hover:bg-indigo-400"
          >
            {isSending ? (
              <Loader2 className="h-4 w-4 animate-spin" />
            ) : (
              <Send className="h-4 w-4" />
            )}
          </button>
        </form>
      </div>
    </aside>
  )
}
