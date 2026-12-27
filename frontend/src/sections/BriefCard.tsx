import type { FormEvent } from 'react'
import { Loader2, RotateCcw, Sparkles } from 'lucide-react'
import { DATASET_SCOPE_NOTE, SAMPLE_BRIEF } from '../lib/constants'
import { formatIndianInteger, parseBudgetInput } from '../lib/format'
import type { PlanningLimits } from '../types/api'

interface BriefCardProps {
  briefText: string
  budgetInput: string
  planningLimits: PlanningLimits | null
  isGenerating: boolean
  hasExistingPlan: boolean
  onBriefChange: (value: string) => void
  onBudgetChange: (formattedValue: string) => void
  onSubmit: () => void
  onReset: () => void
}

export function BriefCard({
  briefText,
  budgetInput,
  planningLimits,
  isGenerating,
  hasExistingPlan,
  onBriefChange,
  onBudgetChange,
  onSubmit,
  onReset,
}: BriefCardProps) {
  const trimmedBrief = briefText.trim()
  const parsedBudget = parseBudgetInput(budgetInput)
  const briefValid = trimmedBrief.length >= 10 && trimmedBrief.length <= 4000
  const budgetValid = parsedBudget !== null && parsedBudget > 0
  const canSubmit = briefValid && budgetValid && !isGenerating

  const handleSubmit = (event: FormEvent) => {
    event.preventDefault()
    if (!canSubmit) return
    onSubmit()
  }

  const handleBudgetInputChange = (raw: string) => {
    const parsed = parseBudgetInput(raw)
    if (parsed === null) {
      onBudgetChange('')
      return
    }
    onBudgetChange(formatIndianInteger(parsed))
  }

  const handleUseSample = () => {
    onBriefChange(SAMPLE_BRIEF)
    if (!parsedBudget && planningLimits?.default_budget_inr) {
      onBudgetChange(formatIndianInteger(planningLimits.default_budget_inr))
    }
  }

  return (
    <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Campaign Brief
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Describe your launch goals and budget in plain language to generate a
            recommendation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleUseSample}
            disabled={isGenerating}
            className="inline-flex items-center gap-1.5 rounded-full border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-medium text-indigo-700 transition hover:border-indigo-300 hover:bg-indigo-100 disabled:opacity-50 dark:border-indigo-500/30 dark:bg-indigo-500/15 dark:text-indigo-200 dark:hover:bg-indigo-500/25"
          >
            <Sparkles className="h-3.5 w-3.5" />
            Use sample brief
          </button>

          {hasExistingPlan && (
            <button
              type="button"
              onClick={onReset}
              disabled={isGenerating}
              className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-white px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50 disabled:opacity-50 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:bg-slate-700"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              New campaign
            </button>
          )}
        </div>
      </div>

      <form onSubmit={handleSubmit} className="mt-4 space-y-4">
        <div>
          <label
            htmlFor="campaign-brief"
            className="block text-xs font-semibold text-slate-700 dark:text-slate-300"
          >
            Brief
          </label>
          <textarea
            id="campaign-brief"
            rows={3}
            value={briefText}
            onChange={(event) => onBriefChange(event.target.value)}
            disabled={isGenerating}
            placeholder="Example: We are launching a budget gaming headset and want launch awareness among students..."
            className="mt-1.5 w-full rounded-xl border border-slate-300 bg-white px-3.5 py-2.5 text-sm leading-relaxed text-slate-900 placeholder-slate-400 transition outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:placeholder-slate-500 dark:focus:border-indigo-400"
          />
          <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
            <span>
              {trimmedBrief.length > 0 && trimmedBrief.length < 10
                ? 'Please write at least 10 characters.'
                : 'Plain-language goals, topics, and exclusions.'}
            </span>
            <span className="tabular-nums">{briefText.length} / 4000</span>
          </div>
        </div>

        <div className="flex flex-col gap-3 sm:flex-row sm:items-end">
          <div className="w-full sm:max-w-[240px]">
            <label
              htmlFor="campaign-budget"
              className="block text-xs font-semibold text-slate-700 dark:text-slate-300"
            >
              Budget (INR)
            </label>
            <div className="relative mt-1.5">
              <span className="pointer-events-none absolute top-1/2 left-3.5 -translate-y-1/2 text-sm font-semibold text-slate-500 dark:text-slate-400">
                ₹
              </span>
              <input
                id="campaign-budget"
                type="text"
                inputMode="numeric"
                value={budgetInput}
                onChange={(event) => handleBudgetInputChange(event.target.value)}
                disabled={isGenerating}
                placeholder={
                  planningLimits?.default_budget_inr
                    ? formatIndianInteger(planningLimits.default_budget_inr)
                    : '10,00,000'
                }
                className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pr-3.5 pl-8 text-sm font-medium tabular-nums text-slate-900 placeholder-slate-400 transition outline-none focus:border-indigo-500 focus:ring-2 focus:ring-indigo-500/20 disabled:opacity-60 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-100 dark:focus:border-indigo-400"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={!canSubmit}
            className="inline-flex h-[42px] items-center justify-center gap-2 rounded-xl bg-indigo-600 px-5 text-sm font-semibold text-white shadow-sm transition hover:bg-indigo-700 focus:outline-none focus:ring-2 focus:ring-indigo-500/40 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-indigo-500 dark:hover:bg-indigo-400"
          >
            {isGenerating ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Generating plan…
              </>
            ) : (
              'Generate plan'
            )}
          </button>
        </div>
      </form>

      <p className="mt-4 text-xs text-slate-500 dark:text-slate-400">
        {DATASET_SCOPE_NOTE}
      </p>
    </section>
  )
}
