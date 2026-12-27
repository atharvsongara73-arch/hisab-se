import { formatCompact } from '../lib/format'

interface RangeBarProps {
  low: number
  mid: number
  high: number
  scaleMax: number
}

// Visualizes exact API-returned low / mid / high values on a normalized bar track.
// Does NOT modify or estimate any numbers.
export function RangeBar({ low, mid, high, scaleMax }: RangeBarProps) {
  const safeMax = scaleMax > 0 ? scaleMax : Math.max(high, 1)
  const leftPct = Math.min(100, Math.max(0, (low / safeMax) * 100))
  const rightPct = Math.min(100, Math.max(leftPct, (high / safeMax) * 100))
  const midPct = Math.min(rightPct, Math.max(leftPct, (mid / safeMax) * 100))
  const widthPct = Math.max(2, rightPct - leftPct)

  return (
    <div className="min-w-[140px] max-w-[200px]">
      <div className="flex items-baseline justify-between gap-2 text-[11px] tabular-nums text-slate-500 dark:text-slate-400">
        <span>{formatCompact(low)}</span>
        <span className="text-xs font-semibold text-slate-900 dark:text-slate-100">
          {formatCompact(mid)}
        </span>
        <span>{formatCompact(high)}</span>
      </div>
      <div
        className="relative mt-1 h-2 w-full rounded-full bg-slate-200 dark:bg-slate-800"
        aria-label={`Expected views: low ${formatCompact(low)}, mid ${formatCompact(mid)}, high ${formatCompact(high)}`}
      >
        <div
          className="absolute top-0 bottom-0 rounded-full bg-indigo-500/35 dark:bg-indigo-400/35"
          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
        />
        <div
          className="absolute top-1/2 h-3 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-indigo-600 dark:bg-indigo-400"
          style={{ left: `${midPct}%` }}
        />
      </div>
    </div>
  )
}
