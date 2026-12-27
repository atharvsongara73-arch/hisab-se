import { AlertCircle, CheckCircle2, Loader2 } from 'lucide-react'
import { ALWAYS_VISIBLE_DISCLAIMER } from '../lib/constants'
import { formatTimestamp } from '../lib/format'
import type { CampaignPlan } from '../types/api'

interface ApproveBarProps {
  plan: CampaignPlan | null
  revertedFromApproved: boolean
  isApproving: boolean
  isBusy: boolean
  onApprove: () => void
}

export function ApproveBar({
  plan,
  revertedFromApproved,
  isApproving,
  isBusy,
  onApprove,
}: ApproveBarProps) {
  const isApproved = plan?.status === 'approved'

  return (
    <footer className="mt-8 border-t border-slate-200 bg-white dark:border-slate-800 dark:bg-slate-900">
      <div className="mx-auto max-w-[1400px] space-y-4 px-4 py-5 sm:px-6 lg:px-8">
        {plan && (
          <div
            className={`flex flex-col justify-between gap-4 rounded-2xl border p-4 sm:flex-row sm:items-center ${
              isApproved
                ? 'border-emerald-200 bg-emerald-50 dark:border-emerald-500/35 dark:bg-emerald-950/30'
                : revertedFromApproved
                  ? 'border-amber-300 bg-amber-50 dark:border-amber-500/40 dark:bg-amber-950/30'
                  : 'border-slate-200 bg-slate-50 dark:border-slate-700 dark:bg-slate-800/70'
            }`}
          >
            <div className="flex items-start gap-3">
              {isApproved ? (
                <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-emerald-600 dark:text-emerald-400" />
              ) : revertedFromApproved ? (
                <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-600 dark:text-amber-400" />
              ) : null}

              <div>
                {isApproved ? (
                  <>
                    <p className="text-sm font-semibold text-emerald-900 dark:text-emerald-200">
                      Plan v{plan.version} approved
                    </p>
                    {plan.approved_at && (
                      <p className="text-xs text-emerald-800/80 dark:text-emerald-300/80">
                        Approved at {formatTimestamp(plan.approved_at)}
                      </p>
                    )}
                  </>
                ) : revertedFromApproved ? (
                  <>
                    <p className="text-sm font-semibold text-amber-950 dark:text-amber-100">
                      Plan updated — returned to draft
                    </p>
                    <p className="text-xs text-amber-900/90 dark:text-amber-200/90">
                      Your latest chat change created plan v{plan.version}. Review
                      and approve again before spending.
                    </p>
                  </>
                ) : (
                  <>
                    <p className="text-sm font-semibold text-slate-900 dark:text-slate-100">
                      Ready to approve plan v{plan.version}?
                    </p>
                    <p className="text-xs text-slate-600 dark:text-slate-400">
                      Approving marks this draft plan as approved on the server.
                    </p>
                  </>
                )}
              </div>
            </div>

            <button
              type="button"
              onClick={onApprove}
              disabled={isApproved || isApproving || isBusy}
              className={`inline-flex w-fit shrink-0 items-center justify-center gap-2 rounded-xl px-5 py-2.5 text-sm font-semibold transition ${
                isApproved
                  ? 'cursor-default border border-emerald-300 bg-white text-emerald-800 dark:border-emerald-500/40 dark:bg-emerald-900/40 dark:text-emerald-200'
                  : 'bg-indigo-600 text-white shadow-sm hover:bg-indigo-700 disabled:cursor-not-allowed disabled:opacity-50 dark:bg-indigo-500 dark:hover:bg-indigo-400'
              }`}
            >
              {isApproving ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Approving…
                </>
              ) : isApproved ? (
                <>
                  <CheckCircle2 className="h-4 w-4" />
                  Approved
                </>
              ) : (
                'Approve this plan'
              )}
            </button>
          </div>
        )}

        <p className="text-center text-xs leading-relaxed text-slate-600 dark:text-slate-400">
          {ALWAYS_VISIBLE_DISCLAIMER}
        </p>
      </div>
    </footer>
  )
}
