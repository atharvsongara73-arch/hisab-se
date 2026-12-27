import { useEffect, useState } from 'react'
import { Check, Loader2 } from 'lucide-react'
import { PLAN_PROGRESS_STEPS } from '../lib/constants'

interface ProgressOverlayProps {
  startedAt: number
}

export function ProgressOverlay({ startedAt }: ProgressOverlayProps) {
  const [elapsedSeconds, setElapsedSeconds] = useState(0)

  useEffect(() => {
    const tick = () => {
      setElapsedSeconds(Math.max(0, Math.floor((Date.now() - startedAt) / 1000)))
    }
    tick()
    const id = window.setInterval(tick, 1000)
    return () => window.clearInterval(id)
  }, [startedAt])

  // Rotate through status steps roughly every 6 seconds
  const activeStepIndex = Math.min(
    PLAN_PROGRESS_STEPS.length - 1,
    Math.floor(elapsedSeconds / 6),
  )

  return (
    <section
      aria-live="polite"
      className="rounded-2xl border border-indigo-200 bg-white p-6 shadow-sm dark:border-indigo-500/30 dark:bg-slate-900 sm:p-8"
    >
      <div className="flex flex-col items-start justify-between gap-4 sm:flex-row sm:items-center">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-indigo-50 text-indigo-600 dark:bg-indigo-500/15 dark:text-indigo-400">
            <Loader2 className="h-5 w-5 animate-spin" />
          </div>
          <div>
            <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              {PLAN_PROGRESS_STEPS[activeStepIndex]}…
            </h2>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Plan generation typically takes 30–40 seconds (timeout: 120 s).
            </p>
          </div>
        </div>

        <span className="rounded-full border border-slate-200 bg-slate-50 px-3 py-1 font-mono text-sm font-semibold tabular-nums text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200">
          {elapsedSeconds}s elapsed
        </span>
      </div>

      <ol className="mt-6 grid grid-cols-1 gap-2 sm:grid-cols-5">
        {PLAN_PROGRESS_STEPS.map((step, index) => {
          const isDone = index < activeStepIndex
          const isActive = index === activeStepIndex
          return (
            <li
              key={step}
              className={`flex items-center gap-2 rounded-lg border px-3 py-2 text-xs font-medium transition ${
                isActive
                  ? 'border-indigo-300 bg-indigo-50 text-indigo-900 dark:border-indigo-500/50 dark:bg-indigo-500/15 dark:text-indigo-200'
                  : isDone
                    ? 'border-emerald-200 bg-emerald-50/70 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300'
                    : 'border-slate-200 bg-slate-50 text-slate-400 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-500'
              }`}
            >
              {isDone ? (
                <Check className="h-3.5 w-3.5 shrink-0" />
              ) : isActive ? (
                <span className="h-2 w-2 shrink-0 rounded-full bg-indigo-600 dark:bg-indigo-400" />
              ) : (
                <span className="h-2 w-2 shrink-0 rounded-full bg-slate-300 dark:bg-slate-700" />
              )}
              <span className="leading-snug">{step}</span>
            </li>
          )
        })}
      </ol>
    </section>
  )
}
