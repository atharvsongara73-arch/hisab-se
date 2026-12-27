import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  ShieldAlert,
  Sparkles,
  XCircle,
} from 'lucide-react'
import type { CampaignStatus, RiskLevel } from '../types/api'
import { formatUSD } from '../lib/format'

export function MockBanner({ reason }: { reason?: string }) {
  return (
    <div
      role="alert"
      className="border-b border-amber-400/70 bg-amber-100 px-4 py-2.5 text-center text-xs font-bold tracking-wide text-amber-950 dark:border-amber-500/40 dark:bg-amber-500/20 dark:text-amber-200 sm:text-sm"
    >
      <span className="inline-flex flex-wrap items-center justify-center gap-2">
        <AlertTriangle className="h-4 w-4 shrink-0" />
        <span>MOCK DATA</span>
        {reason && <span className="font-normal">— {reason}</span>}
      </span>
    </div>
  )
}

export function StatusBadge({ status }: { status: CampaignStatus }) {
  const isApproved = status === 'approved'
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-semibold uppercase tracking-wide ${
        isApproved
          ? 'border-emerald-300 bg-emerald-50 text-emerald-800 dark:border-emerald-500/40 dark:bg-emerald-500/15 dark:text-emerald-300'
          : 'border-indigo-300 bg-indigo-50 text-indigo-800 dark:border-indigo-500/40 dark:bg-indigo-500/15 dark:text-indigo-300'
      }`}
    >
      {isApproved ? (
        <CheckCircle2 className="h-3.5 w-3.5" />
      ) : (
        <span className="h-1.5 w-1.5 rounded-full bg-indigo-600 dark:bg-indigo-400" />
      )}
      {status}
    </span>
  )
}

export function RiskBadge({ level, score }: { level: RiskLevel; score: number }) {
  const classes: Record<RiskLevel, string> = {
    low: 'border-emerald-200 bg-emerald-50 text-emerald-800 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-300',
    medium:
      'border-amber-200 bg-amber-50 text-amber-800 dark:border-amber-500/30 dark:bg-amber-500/10 dark:text-amber-300',
    high: 'border-rose-200 bg-rose-50 text-rose-800 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-300',
  }

  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-xs font-medium capitalize ${classes[level]}`}
    >
      {level === 'high' && <ShieldAlert className="h-3 w-3" />}
      {level} · {score.toFixed(2)}
    </span>
  )
}

export function LlmBadge({
  llmUsed,
  costUsd,
  model,
}: {
  llmUsed?: boolean
  costUsd?: number
  model?: string
}) {
  if (llmUsed === undefined && costUsd === undefined) return null

  return (
    <span
      title={model ? `Model: ${model}` : undefined}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${
        llmUsed
          ? 'border-indigo-200 bg-indigo-50 text-indigo-800 dark:border-indigo-500/30 dark:bg-indigo-500/15 dark:text-indigo-200'
          : 'border-slate-200 bg-slate-100 text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
      }`}
    >
      {llmUsed ? (
        <Sparkles className="h-3 w-3" />
      ) : (
        <Cpu className="h-3 w-3" />
      )}
      <span>{llmUsed ? 'LLM used' : 'Deterministic'}</span>
      {costUsd !== undefined && (
        <span className="border-l border-current/20 pl-1.5 font-semibold">
          {formatUSD(costUsd)}
        </span>
      )}
    </span>
  )
}

export function ConstraintBadge({
  rule,
  actual,
  limit,
  satisfied,
}: {
  rule: string
  actual: string
  limit: string
  satisfied: boolean
}) {
  return (
    <div
      className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs ${
        satisfied
          ? 'border-emerald-200 bg-emerald-50 text-emerald-900 dark:border-emerald-500/30 dark:bg-emerald-500/10 dark:text-emerald-200'
          : 'border-rose-200 bg-rose-50 text-rose-900 dark:border-rose-500/30 dark:bg-rose-500/10 dark:text-rose-200'
      }`}
      title={`${rule}: actual ${actual} (limit ${limit})`}
    >
      {satisfied ? (
        <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-600 dark:text-emerald-400" />
      ) : (
        <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-600 dark:text-rose-400" />
      )}
      <span className="font-semibold">{rule.replace(/_/g, ' ')}</span>
      <span className="opacity-75">
        {actual} ({limit})
      </span>
    </div>
  )
}
