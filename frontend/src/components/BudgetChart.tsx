import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { PlannedCreator } from '../types/api'
import { formatCompact, formatINR } from '../lib/format'

interface BudgetChartProps {
  creators: PlannedCreator[]
  isDark: boolean
}

interface ChartDatum {
  name: string
  fullName: string
  cost: number
  posts: number
  tier: string
}

interface TooltipProps {
  active?: boolean
  payload?: ReadonlyArray<{
    payload?: ChartDatum
  }>
}

function CostTooltip({ active, payload }: TooltipProps) {
  if (!active || !payload || payload.length === 0) return null
  const datum = payload[0]?.payload
  if (!datum) return null

  return (
    <div className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs shadow-lg dark:border-slate-700 dark:bg-slate-900">
      <p className="font-semibold text-slate-900 dark:text-slate-100">
        {datum.fullName}
      </p>
      <p className="mt-1 tabular-nums text-indigo-700 dark:text-indigo-300">
        {formatINR(datum.cost)} · {datum.posts} post{datum.posts === 1 ? '' : 's'}
      </p>
      <p className="capitalize text-slate-500 dark:text-slate-400">
        {datum.tier} tier
      </p>
    </div>
  )
}

export function BudgetChart({ creators, isDark }: BudgetChartProps) {
  if (creators.length === 0) return null

  const data: ChartDatum[] = creators.map((creator) => ({
    name:
      creator.name.length > 16
        ? `${creator.name.slice(0, 15)}…`
        : creator.name,
    fullName: creator.name,
    cost: creator.cost,
    posts: creator.posts,
    tier: creator.tier,
  }))

  const gridColor = isDark ? '#1e293b' : '#e2e8f0'
  const tickColor = isDark ? '#94a3b8' : '#475569'
  const barColor = isDark ? '#818cf8' : '#4f46e5'

  return (
    <div className="h-[250px] w-full">
      <ResponsiveContainer width="100%" height="100%">
        <BarChart data={data} margin={{ top: 8, right: 12, left: 4, bottom: 20 }}>
          <CartesianGrid stroke={gridColor} strokeDasharray="3 3" vertical={false} />
          <XAxis
            dataKey="name"
            axisLine={false}
            tickLine={false}
            tick={{ fill: tickColor, fontSize: 11 }}
            interval={0}
            angle={data.length > 5 ? -20 : 0}
            textAnchor={data.length > 5 ? 'end' : 'middle'}
            height={data.length > 5 ? 52 : 30}
          />
          <YAxis
            axisLine={false}
            tickLine={false}
            tick={{ fill: tickColor, fontSize: 11 }}
            tickFormatter={(value: number) => `₹${formatCompact(value)}`}
          />
          <Tooltip content={<CostTooltip />} cursor={{ fill: isDark ? 'rgba(99,102,241,0.1)' : 'rgba(79,70,229,0.06)' }} />
          <Bar dataKey="cost" fill={barColor} radius={[6, 6, 0, 0]} maxBarSize={56} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}
