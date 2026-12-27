const inrFormatter = new Intl.NumberFormat('en-IN', {
  style: 'currency',
  currency: 'INR',
  maximumFractionDigits: 0,
})

const indianIntFormatter = new Intl.NumberFormat('en-IN', {
  maximumFractionDigits: 0,
})

const compactFormatter = new Intl.NumberFormat('en-US', {
  notation: 'compact',
  maximumFractionDigits: 1,
})

const usdFormatter = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  minimumFractionDigits: 4,
  maximumFractionDigits: 6,
})

export function formatINR(value: number): string {
  return inrFormatter.format(value)
}

export function formatIndianInteger(value: number): string {
  return indianIntFormatter.format(value)
}

export function formatCompact(value: number): string {
  if (Math.abs(value) < 1000) {
    return String(Math.round(value))
  }
  return compactFormatter.format(value)
}

export function formatUSD(value: number): string {
  if (value === 0) return '$0.00'
  return usdFormatter.format(value)
}

export function formatLatencyMs(ms: number): string {
  if (ms < 1000) return `${ms} ms`
  return `${(ms / 1000).toFixed(1)} s`
}

export function formatTimestamp(iso: string): string {
  const date = new Date(iso)
  if (Number.isNaN(date.getTime())) return iso
  return new Intl.DateTimeFormat('en-IN', {
    dateStyle: 'medium',
    timeStyle: 'short',
  }).format(date)
}

export function humanizeIdentifier(value: string): string {
  return value
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (char) => char.toUpperCase())
}

export function parseBudgetInput(raw: string): number | null {
  const digitsOnly = raw.replace(/[^0-9]/g, '')
  if (!digitsOnly) return null
  const parsed = Number.parseInt(digitsOnly, 10)
  if (!Number.isFinite(parsed) || parsed <= 0) return null
  return parsed
}
