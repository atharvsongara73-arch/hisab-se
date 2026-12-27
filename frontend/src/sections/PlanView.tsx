import { Fragment, useState } from 'react'
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Clock,
  HelpCircle,
  History,
  Info,
  Scale,
  ShieldAlert,
  Users,
} from 'lucide-react'
import type { CampaignPlan, PlannedCreator, RejectedCandidate } from '../types/api'
import {
  formatCompact,
  formatINR,
  formatIndianInteger,
  formatLatencyMs,
  formatTimestamp,
  humanizeIdentifier,
} from '../lib/format'
import {
  ConstraintBadge,
  LlmBadge,
  MockBanner,
  RiskBadge,
  StatusBadge,
} from '../components/Badges'
import { BudgetChart } from '../components/BudgetChart'
import { RangeBar } from '../components/RangeBar'

interface PlanViewProps {
  plan: CampaignPlan
  latestPlanVersion: number
  versionHistory: CampaignPlan[]
  selectedCreatorId: string | null
  isDark: boolean
  updateNotice: string | null
  onSelectVersion: (planId: string) => void
  onSelectCreator: (creator: PlannedCreator) => void
  onAskWhyNot: (candidate: RejectedCandidate) => void
  onDismissNotice: () => void
}

export function PlanView({
  plan,
  latestPlanVersion,
  versionHistory,
  selectedCreatorId,
  isDark,
  updateNotice,
  onSelectVersion,
  onSelectCreator,
  onAskWhyNot,
  onDismissNotice,
}: PlanViewProps) {
  const [expandedCreatorIds, setExpandedCreatorIds] = useState<Set<string>>(
    () => new Set(),
  )
  const [showAllRejected, setShowAllRejected] = useState(false)

  const toggleExpanded = (creatorId: string) => {
    setExpandedCreatorIds((prev) => {
      const next = new Set(prev)
      if (next.has(creatorId)) {
        next.delete(creatorId)
      } else {
        next.add(creatorId)
      }
      return next
    })
  }

  // Exact count of posts across the creator rows returned by the API
  const totalPosts = plan.selected_creators.reduce(
    (sum, creator) => sum + creator.posts,
    0,
  )

  const maxHighViews = plan.selected_creators.reduce(
    (max, creator) => Math.max(max, creator.expected_result.high),
    0,
  )

  const isInfeasible =
    Boolean(plan.infeasibility_explanation) || plan.selected_creators.length === 0

  const ablationEntries = Object.entries(plan.plan_without_each_agent)
  const visibleRejected = showAllRejected
    ? plan.rejected_candidates
    : plan.rejected_candidates.slice(0, 8)

  const similarRisk = plan.similar_creators_risk_example

  return (
    <div className="space-y-5">
      {/* Update banner after chat turn */}
      {updateNotice && (
        <div
          role="status"
          className="flex items-center justify-between gap-3 rounded-xl border border-indigo-200 bg-indigo-50 px-4 py-2.5 text-sm font-medium text-indigo-900 dark:border-indigo-500/35 dark:bg-indigo-500/15 dark:text-indigo-200"
        >
          <span>{updateNotice}</span>
          <button
            type="button"
            onClick={onDismissNotice}
            className="text-xs font-semibold underline hover:no-underline"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Plan-level mock banner when plan itself is mock */}
      {plan.is_mock && (
        <div className="overflow-hidden rounded-xl border border-amber-400/70 dark:border-amber-500/40">
          <MockBanner reason="This plan was returned with is_mock=true." />
        </div>
      )}

      {/* Header meta bar + Version history + Constraints */}
      <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="text-lg font-bold text-slate-900 dark:text-white">
              Spending Plan
            </h2>
            <span className="rounded-full bg-slate-100 px-2.5 py-0.5 font-mono text-xs font-semibold text-slate-700 dark:bg-slate-800 dark:text-slate-200">
              v{plan.version}
            </span>
            <StatusBadge status={plan.status} />
            <LlmBadge
              llmUsed={plan.llm_used ?? plan.llm_cost?.llm_used}
              costUsd={plan.llm_cost?.total_cost_usd}
              model={plan.llm_cost?.model}
            />
          </div>

          <div className="flex flex-wrap items-center gap-3 text-xs text-slate-500 dark:text-slate-400">
            {plan.plan_as_of_date && (
              <span>
                As of{' '}
                <strong className="font-medium text-slate-700 dark:text-slate-200">
                  {formatTimestamp(plan.plan_as_of_date)}
                </strong>
              </span>
            )}
            {plan.latency && (
              <span className="inline-flex items-center gap-1 tabular-nums">
                <Clock className="h-3.5 w-3.5" />
                {formatLatencyMs(plan.latency.total_ms)}
              </span>
            )}
          </div>
        </div>

        {/* Version history pills (this session) */}
        {versionHistory.length > 1 && (
          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-100 pt-3 dark:border-slate-800">
            <span className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 dark:text-slate-400">
              <History className="h-3.5 w-3.5" />
              Session versions:
            </span>
            {versionHistory.map((item) => {
              const isCurrent = item.plan_id === plan.plan_id
              return (
                <button
                  key={item.plan_id}
                  type="button"
                  onClick={() => onSelectVersion(item.plan_id)}
                  className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold transition ${
                    isCurrent
                      ? 'border-indigo-600 bg-indigo-600 text-white dark:border-indigo-400 dark:bg-indigo-500'
                      : 'border-slate-200 bg-slate-50 text-slate-700 hover:border-indigo-300 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300'
                  }`}
                >
                  v{item.version}
                  {item.status === 'approved' ? ' ✓' : ''}
                </button>
              )
            })}
            {plan.version < latestPlanVersion && (
              <span className="text-xs text-amber-700 dark:text-amber-300">
                Viewing older version (latest is v{latestPlanVersion})
              </span>
            )}
          </div>
        )}

        {/* Constraint check badges */}
        {plan.constraint_check?.rules && plan.constraint_check.rules.length > 0 && (
          <div className="mt-4 border-t border-slate-100 pt-4 dark:border-slate-800">
            <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Constraint Checks ({plan.constraint_check.all_satisfied ? 'All passed' : 'Attention needed'})
            </p>
            <div className="flex flex-wrap gap-2">
              {plan.constraint_check.rules.map((rule) => (
                <ConstraintBadge
                  key={rule.rule}
                  rule={rule.rule}
                  actual={rule.actual}
                  limit={rule.limit}
                  satisfied={rule.satisfied}
                />
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Budget summary cards */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-5">
        <SummaryStat label="Total Budget" value={formatINR(plan.budget_inr)} />
        <SummaryStat
          label="Spent"
          value={formatINR(plan.total_cost_inr)}
          sublabel={
            plan.constraint_check?.budget_utilization_pct !== undefined
              ? `${plan.constraint_check.budget_utilization_pct.toFixed(1)}% utilized`
              : undefined
          }
          highlight
        />
        <SummaryStat
          label="Remaining"
          value={formatINR(plan.remaining_budget_inr)}
        />
        <SummaryStat
          label="Creators"
          value={String(plan.selected_creators.length)}
        />
        <SummaryStat
          label="Posts"
          value={String(totalPosts)}
        />
      </section>

      {/* Expected total views range */}
      {plan.expected_total && !isInfeasible && (
        <section className="flex flex-col justify-between gap-3 rounded-2xl border border-slate-200 bg-white px-5 py-4 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:flex-row sm:items-center">
          <div>
            <p className="text-xs font-semibold uppercase tracking-wide text-slate-500 dark:text-slate-400">
              Expected Total {humanizeIdentifier(plan.expected_total.metric)}
            </p>
            <p className="mt-1 text-lg font-bold tabular-nums text-slate-900 dark:text-white">
              {formatCompact(plan.expected_total.mid)}{' '}
              <span className="text-sm font-normal text-slate-500 dark:text-slate-400">
                mid estimate ({formatCompact(plan.expected_total.low)} –{' '}
                {formatCompact(plan.expected_total.high)})
              </span>
            </p>
          </div>
          <RangeBar
            low={plan.expected_total.low}
            mid={plan.expected_total.mid}
            high={plan.expected_total.high}
            scaleMax={plan.expected_total.high}
          />
        </section>
      )}

      {/* Infeasibility explanation OR Creators + Chart */}
      {isInfeasible ? (
        <section
          role="alert"
          className="rounded-2xl border border-amber-300 bg-amber-50 p-6 dark:border-amber-500/40 dark:bg-amber-950/30"
        >
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
            <div>
              <h3 className="text-base font-semibold text-amber-950 dark:text-amber-100">
                No feasible plan found
              </h3>
              <p className="mt-1.5 text-sm leading-relaxed text-amber-900 dark:text-amber-200/90">
                {plan.infeasibility_explanation ??
                  'The backend returned zero eligible creators for this brief and constraint set.'}
              </p>
              <p className="mt-2 text-xs text-amber-800 dark:text-amber-300/80">
                Try adjusting your brief to gaming or tech-review topics, or ask
                in chat to adjust budget or limits.
              </p>
            </div>
          </div>
        </section>
      ) : (
        <>
          {/* Selected Creators table (desktop) & cards (mobile) */}
          <section className="rounded-2xl border border-slate-200 bg-white shadow-sm dark:border-slate-800 dark:bg-slate-900">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 px-5 py-4 dark:border-slate-800">
              <div className="flex items-center gap-2">
                <Users className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
                <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                  Selected Creators
                </h3>
              </div>
              <p className="text-xs text-slate-500 dark:text-slate-400">
                Click a row to select for quick chat actions or expand reasons.
              </p>
            </div>

            {/* Desktop table */}
            <div className="hidden overflow-x-auto md:block">
              <table className="w-full min-w-[780px] border-collapse text-left text-sm">
                <thead>
                  <tr className="border-b border-slate-100 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:text-slate-400">
                    <th className="px-5 py-3">Creator</th>
                    <th className="px-3 py-3">Tier</th>
                    <th className="px-3 py-3 text-right">Followers</th>
                    <th className="px-3 py-3 text-right">Posts</th>
                    <th className="px-3 py-3 text-right">Cost</th>
                    <th className="px-3 py-3">Expected Views (L / M / H)</th>
                    <th className="px-3 py-3">Risk</th>
                    <th className="px-3 py-3">Flags</th>
                    <th className="px-4 py-3 text-right">Why</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                  {plan.selected_creators.map((creator) => {
                    const isExpanded = expandedCreatorIds.has(creator.creator_id)
                    const isSelected = selectedCreatorId === creator.creator_id
                    return (
                      <Fragment key={creator.creator_id}>
                        <tr
                          onClick={() => onSelectCreator(creator)}
                          className={`cursor-pointer transition ${
                            isSelected
                              ? 'bg-indigo-50/70 dark:bg-indigo-500/10'
                              : 'hover:bg-slate-50 dark:hover:bg-slate-800/50'
                          }`}
                        >
                          <td className="px-5 py-3.5">
                            <p className="font-semibold text-slate-900 dark:text-slate-100">
                              {creator.name}
                            </p>
                            {creator.handle && creator.handle !== creator.creator_id && (
                              <p className="text-xs text-slate-500 dark:text-slate-400">
                                {creator.handle}
                              </p>
                            )}
                          </td>
                          <td className="px-3 py-3.5">
                            <span className="rounded bg-slate-100 px-2 py-0.5 text-xs font-medium capitalize text-slate-700 dark:bg-slate-800 dark:text-slate-300">
                              {creator.tier}
                            </span>
                          </td>
                          <td className="px-3 py-3.5 text-right tabular-nums text-slate-700 dark:text-slate-300">
                            {formatCompact(creator.followers)}
                          </td>
                          <td className="px-3 py-3.5 text-right font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                            {creator.posts}
                          </td>
                          <td className="px-3 py-3.5 text-right font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                            {formatINR(creator.cost)}
                          </td>
                          <td className="px-3 py-3.5">
                            <RangeBar
                              low={creator.expected_result.low}
                              mid={creator.expected_result.mid}
                              high={creator.expected_result.high}
                              scaleMax={maxHighViews}
                            />
                          </td>
                          <td className="px-3 py-3.5">
                            <RiskBadge
                              level={creator.risk.level}
                              score={creator.risk.score}
                            />
                          </td>
                          <td className="px-3 py-3.5">
                            <div className="flex max-w-[160px] flex-wrap gap-1">
                              {creator.audit_flags.length > 0 ? (
                                creator.audit_flags.map((flag) => (
                                  <span
                                    key={flag}
                                    className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-500/15 dark:text-amber-200"
                                  >
                                    {flag.replace(/_/g, ' ')}
                                  </span>
                                ))
                              ) : (
                                <span className="text-xs text-slate-400">None</span>
                              )}
                            </div>
                          </td>
                          <td className="px-4 py-3.5 text-right">
                            <button
                              type="button"
                              aria-expanded={isExpanded}
                              aria-label={
                                isExpanded
                                  ? `Hide reasons for ${creator.name}`
                                  : `Show reasons for ${creator.name}`
                              }
                              onClick={(event) => {
                                event.stopPropagation()
                                toggleExpanded(creator.creator_id)
                              }}
                              className="inline-flex h-7 w-7 items-center justify-center rounded-lg border border-slate-200 text-slate-600 transition hover:border-indigo-300 hover:text-indigo-600 dark:border-slate-700 dark:text-slate-300"
                            >
                              {isExpanded ? (
                                <ChevronUp className="h-4 w-4" />
                              ) : (
                                <ChevronDown className="h-4 w-4" />
                              )}
                            </button>
                          </td>
                        </tr>

                        {isExpanded && (
                          <tr className="bg-slate-50/80 dark:bg-slate-950/60">
                            <td colSpan={9} className="px-5 py-3.5">
                              <div className="space-y-1.5 text-xs">
                                <p className="text-slate-600 dark:text-slate-300">
                                  <strong className="font-semibold text-slate-900 dark:text-slate-100">
                                    Risk summary:
                                  </strong>{' '}
                                  {creator.risk.summary}
                                </p>
                                <p className="text-slate-500 dark:text-slate-400">
                                  Unit cost: {formatINR(creator.unit_cost_inr)} / post ·
                                  Followers: {formatIndianInteger(creator.followers)} ·
                                  ID: <span className="font-mono">{creator.creator_id}</span>
                                </p>
                                {creator.reasons.length > 0 && (
                                  <ul className="mt-2 list-disc space-y-1 pl-5 text-slate-700 dark:text-slate-300">
                                    {creator.reasons.map((reason, idx) => (
                                      <li key={idx}>{reason}</li>
                                    ))}
                                  </ul>
                                )}
                              </div>
                            </td>
                          </tr>
                        )}
                      </Fragment>
                    )
                  })}
                </tbody>
              </table>
            </div>

            {/* Mobile stacked cards */}
            <div className="divide-y divide-slate-100 dark:divide-slate-800 md:hidden">
              {plan.selected_creators.map((creator) => {
                const isExpanded = expandedCreatorIds.has(creator.creator_id)
                const isSelected = selectedCreatorId === creator.creator_id
                return (
                  <div
                    key={creator.creator_id}
                    onClick={() => onSelectCreator(creator)}
                    className={`p-4 ${
                      isSelected ? 'bg-indigo-50/60 dark:bg-indigo-500/10' : ''
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <p className="font-semibold text-slate-900 dark:text-slate-100">
                          {creator.name}
                        </p>
                        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                          <span className="capitalize">{creator.tier}</span> ·{' '}
                          {formatCompact(creator.followers)} followers
                        </p>
                      </div>
                      <RiskBadge
                        level={creator.risk.level}
                        score={creator.risk.score}
                      />
                    </div>

                    <div className="mt-3 grid grid-cols-2 gap-2 text-xs">
                      <div>
                        <span className="text-slate-500 dark:text-slate-400">
                          Posts
                        </span>
                        <p className="font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                          {creator.posts}
                        </p>
                      </div>
                      <div>
                        <span className="text-slate-500 dark:text-slate-400">
                          Cost
                        </span>
                        <p className="font-semibold tabular-nums text-slate-900 dark:text-slate-100">
                          {formatINR(creator.cost)}
                        </p>
                      </div>
                    </div>

                    <div className="mt-3">
                      <p className="mb-1 text-[11px] text-slate-500 dark:text-slate-400">
                        Expected Views (low / mid / high)
                      </p>
                      <RangeBar
                        low={creator.expected_result.low}
                        mid={creator.expected_result.mid}
                        high={creator.expected_result.high}
                        scaleMax={maxHighViews}
                      />
                    </div>

                    {creator.audit_flags.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1">
                        {creator.audit_flags.map((flag) => (
                          <span
                            key={flag}
                            className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 dark:bg-amber-500/15 dark:text-amber-200"
                          >
                            {flag.replace(/_/g, ' ')}
                          </span>
                        ))}
                      </div>
                    )}

                    <button
                      type="button"
                      onClick={(event) => {
                        event.stopPropagation()
                        toggleExpanded(creator.creator_id)
                      }}
                      className="mt-3 inline-flex items-center gap-1 text-xs font-semibold text-indigo-600 dark:text-indigo-400"
                    >
                      {isExpanded ? 'Hide reasons' : 'Show reasons'}
                      {isExpanded ? (
                        <ChevronUp className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronDown className="h-3.5 w-3.5" />
                      )}
                    </button>

                    {isExpanded && (
                      <div className="mt-2 space-y-1.5 rounded-lg bg-slate-50 p-3 text-xs dark:bg-slate-950/60">
                        <p className="text-slate-600 dark:text-slate-300">
                          {creator.risk.summary}
                        </p>
                        {creator.reasons.length > 0 && (
                          <ul className="list-disc space-y-1 pl-4 text-slate-700 dark:text-slate-300">
                            {creator.reasons.map((reason, idx) => (
                              <li key={idx}>{reason}</li>
                            ))}
                          </ul>
                        )}
                      </div>
                    )}
                  </div>
                )
              })}
            </div>
          </section>

          {/* Budget distribution chart */}
          <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Budget Distribution
            </h3>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Cost allocated per selected creator (exact INR from the API)
            </p>
            <div className="mt-4">
              <BudgetChart creators={plan.selected_creators} isDark={isDark} />
            </div>
          </section>
        </>
      )}

      {/* Rejected Candidates */}
      {plan.rejected_candidates.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
                Rejected Candidates ({plan.rejected_candidates.length})
              </h3>
              <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                Creators excluded by eligibility rules, brand-fit checks, or
                audit risk.
              </p>
            </div>
            {plan.rejected_candidates.length > 8 && (
              <button
                type="button"
                onClick={() => setShowAllRejected((prev) => !prev)}
                className="text-xs font-semibold text-indigo-600 hover:underline dark:text-indigo-400"
              >
                {showAllRejected
                  ? 'Show fewer'
                  : `Show all ${plan.rejected_candidates.length}`}
              </button>
            )}
          </div>

          <ul className="mt-4 divide-y divide-slate-100 dark:divide-slate-800">
            {visibleRejected.map((candidate) => (
              <li
                key={candidate.creator_id}
                className="flex flex-col justify-between gap-2 py-3 sm:flex-row sm:items-start"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      {candidate.name}
                    </span>
                    <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[11px] capitalize text-slate-600 dark:bg-slate-800 dark:text-slate-300">
                      {candidate.tier}
                    </span>
                    <span className="text-xs tabular-nums text-slate-500 dark:text-slate-400">
                      {formatCompact(candidate.followers)} followers
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-300">
                    {candidate.reason}
                  </p>
                  {candidate.audit_flags.length > 0 && (
                    <div className="mt-1.5 flex flex-wrap gap-1">
                      {candidate.audit_flags.map((flag) => (
                        <span
                          key={flag}
                          className="rounded bg-rose-50 px-1.5 py-0.5 text-[10px] font-medium text-rose-800 dark:bg-rose-500/15 dark:text-rose-200"
                        >
                          {flag.replace(/_/g, ' ')}
                        </span>
                      ))}
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  onClick={() => onAskWhyNot(candidate)}
                  className="inline-flex w-fit shrink-0 items-center gap-1 rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1 text-xs font-medium text-slate-700 transition hover:border-indigo-300 hover:text-indigo-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300 dark:hover:border-indigo-500 dark:hover:text-indigo-300"
                >
                  <HelpCircle className="h-3.5 w-3.5" />
                  Ask why not
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}

      {/* What would change this plan */}
      {plan.what_would_change_plan.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
          <div className="flex items-center gap-2">
            <Info className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              What Would Change This Plan
            </h3>
          </div>
          <ul className="mt-3 list-disc space-y-1.5 pl-5 text-sm text-slate-700 dark:text-slate-300">
            {plan.what_would_change_plan.map((item, idx) => (
              <li key={idx}>{item}</li>
            ))}
          </ul>
        </section>
      )}

      {/* Agent Disagreements */}
      {plan.agent_disagreements.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
          <div className="flex items-center gap-2">
            <Scale className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Agent Disagreements
            </h3>
          </div>
          <div className="mt-4 space-y-3">
            {plan.agent_disagreements.map((disagreement, idx) => (
              <article
                key={idx}
                className="rounded-xl border border-slate-200 bg-slate-50/70 p-4 dark:border-slate-800 dark:bg-slate-950/60"
              >
                <p className="text-sm font-medium text-slate-900 dark:text-slate-100">
                  {disagreement.summary}
                </p>
                <div className="mt-2 space-y-1 text-xs text-slate-600 dark:text-slate-300">
                  <p>
                    <strong className="font-semibold text-slate-800 dark:text-slate-200">
                      Resolution:
                    </strong>{' '}
                    {disagreement.resolution}
                  </p>
                  <p>
                    <strong className="font-semibold text-slate-800 dark:text-slate-200">
                      Reason:
                    </strong>{' '}
                    {disagreement.reason}
                  </p>
                </div>
                {disagreement.agents_involved.length > 0 && (
                  <div className="mt-2.5 flex flex-wrap gap-1.5">
                    {disagreement.agents_involved.map((agent) => (
                      <span
                        key={agent}
                        className="rounded-full border border-indigo-200 bg-indigo-50 px-2 py-0.5 text-[11px] font-medium text-indigo-800 dark:border-indigo-500/30 dark:bg-indigo-500/15 dark:text-indigo-200"
                      >
                        {humanizeIdentifier(agent)}
                      </span>
                    ))}
                  </div>
                )}
              </article>
            ))}
          </div>
        </section>
      )}

      {/* Optional Similar Creators Risk Example (hidden when null/missing) */}
      {similarRisk && similarRisk.explanation && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-indigo-600 dark:text-indigo-400" />
            <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
              Risk Comparison Example
            </h3>
          </div>
          <p className="mt-2 text-sm text-slate-700 dark:text-slate-300">
            {similarRisk.explanation}
          </p>
        </section>
      )}

      {/* Plan without each agent (ablation table) */}
      {ablationEntries.length > 0 && (
        <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900 sm:p-6">
          <h3 className="text-base font-semibold text-slate-900 dark:text-slate-100">
            Plan Without Each Agent
          </h3>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Counterfactual comparison returned by the backend showing how removing
            each agent changes the plan.
          </p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[640px] border-collapse text-left text-sm">
              <thead>
                <tr className="border-b border-slate-100 text-[11px] font-semibold uppercase tracking-wider text-slate-500 dark:border-slate-800 dark:text-slate-400">
                  <th className="py-2.5 pr-4">Agent Removed</th>
                  <th className="px-3 py-2.5 text-right">Creators</th>
                  <th className="px-3 py-2.5 text-right">Total Cost</th>
                  <th className="px-3 py-2.5 text-right">Expected Views (Mid)</th>
                  <th className="py-2.5 pl-4">Impact Summary</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800">
                {ablationEntries.map(([key, ablation]) => (
                  <tr key={key}>
                    <td className="py-3 pr-4 font-semibold text-slate-900 dark:text-slate-100">
                      {humanizeIdentifier(ablation.agent_removed)}
                    </td>
                    <td className="px-3 py-3 text-right tabular-nums text-slate-700 dark:text-slate-300">
                      {ablation.selected_creator_count}
                    </td>
                    <td className="px-3 py-3 text-right tabular-nums text-slate-700 dark:text-slate-300">
                      {formatINR(ablation.total_cost_inr)}
                    </td>
                    <td className="px-3 py-3 text-right font-medium tabular-nums text-slate-900 dark:text-slate-100">
                      {formatCompact(ablation.expected_result_mid)}
                    </td>
                    <td className="py-3 pl-4 text-xs text-slate-600 dark:text-slate-300">
                      {ablation.delta_summary}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* Backend plan provenance disclaimer */}
      {plan.disclaimer && (
        <p className="px-1 text-xs text-slate-500 dark:text-slate-400">
          {plan.disclaimer}
        </p>
      )}
    </div>
  )
}

function SummaryStat({
  label,
  value,
  sublabel,
  highlight = false,
}: {
  label: string
  value: string
  sublabel?: string
  highlight?: boolean
}) {
  return (
    <div
      className={`rounded-2xl border p-4 shadow-sm ${
        highlight
          ? 'border-indigo-200 bg-indigo-50/70 dark:border-indigo-500/35 dark:bg-indigo-500/10'
          : 'border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900'
      }`}
    >
      <p className="text-xs font-medium text-slate-500 dark:text-slate-400">
        {label}
      </p>
      <p
        className={`mt-1.5 text-xl font-bold tabular-nums tracking-tight ${
          highlight
            ? 'text-indigo-900 dark:text-indigo-200'
            : 'text-slate-900 dark:text-white'
        }`}
      >
        {value}
      </p>
      {sublabel && (
        <p className="mt-0.5 text-[11px] tabular-nums text-indigo-700/80 dark:text-indigo-300/80">
          {sublabel}
        </p>
      )}
    </div>
  )
}
