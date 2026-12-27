import { Activity, Loader2, Moon, Sun, Wallet } from 'lucide-react'
import type { HealthResponse } from '../types/api'
import type { ThemeMode } from '../lib/storage'

interface HeaderProps {
  health: HealthResponse | null
  healthError: boolean
  isWaking: boolean
  isMockModeEnv: boolean
  theme: ThemeMode
  onToggleTheme: () => void
  onRetryHealth: () => void
}

export function Header({
  health,
  healthError,
  isWaking,
  isMockModeEnv,
  theme,
  onToggleTheme,
  onRetryHealth,
}: HeaderProps) {
  return (
    <header className="border-b border-slate-200 bg-white/90 backdrop-blur dark:border-slate-800 dark:bg-slate-900/90">
      <div className="mx-auto flex max-w-[1400px] flex-wrap items-center justify-between gap-3 px-4 py-3.5 sm:px-6 lg:px-8">
        {/* Brand */}
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-sm">
            <Wallet className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-lg font-bold tracking-tight text-slate-900 dark:text-white">
              HISAB SE
            </h1>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              AI Influencer-Marketing Budget Planner · ENCODE × Live2.ai
            </p>
          </div>
        </div>

        {/* Health + Theme */}
        <div className="flex flex-wrap items-center gap-2">
          {health ? (
            <div
              className="inline-flex items-center gap-2 rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-200"
              title={`API v${health.version} · DB: ${health.database.dialect} (${health.database.status})`}
            >
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              <span className="font-semibold">{health.planner_mode}</span>
              <span className="text-slate-400 dark:text-slate-500">·</span>
              <span className="tabular-nums">
                {health.dataset.creators_count.toLocaleString('en-IN')} creators
              </span>
              {(health.is_mock_planner || isMockModeEnv) && (
                <span className="rounded bg-amber-100 px-1.5 py-0.5 text-[10px] font-bold uppercase text-amber-800 dark:bg-amber-500/20 dark:text-amber-300">
                  mock
                </span>
              )}
            </div>
          ) : isWaking ? (
            <button
              type="button"
              onClick={onRetryHealth}
              className="inline-flex items-center gap-1.5 rounded-full border border-amber-300 bg-amber-50 px-3 py-1.5 text-xs font-medium text-amber-800 dark:border-amber-500/40 dark:bg-amber-500/15 dark:text-amber-200"
            >
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Waking server…
            </button>
          ) : healthError ? (
            <button
              type="button"
              onClick={onRetryHealth}
              className="inline-flex items-center gap-1.5 rounded-full border border-rose-300 bg-rose-50 px-3 py-1.5 text-xs font-medium text-rose-800 hover:bg-rose-100 dark:border-rose-500/40 dark:bg-rose-500/15 dark:text-rose-200"
            >
              <Activity className="h-3.5 w-3.5" />
              Server unreachable · Retry
            </button>
          ) : (
            <div className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-500 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400">
              <Loader2 className="h-3.5 w-3.5 animate-spin" />
              Connecting…
            </div>
          )}

          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={
              theme === 'dark' ? 'Switch to light theme' : 'Switch to dark theme'
            }
            className="inline-flex h-8 w-8 items-center justify-center rounded-full border border-slate-200 bg-white text-slate-600 transition hover:border-indigo-300 hover:text-indigo-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-500 dark:hover:text-indigo-300"
          >
            {theme === 'dark' ? (
              <Sun className="h-4 w-4" />
            ) : (
              <Moon className="h-4 w-4" />
            )}
          </button>
        </div>
      </div>
    </header>
  )
}
