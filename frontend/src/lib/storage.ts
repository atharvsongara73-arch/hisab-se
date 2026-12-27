const CAMPAIGN_ID_KEY = 'hisab_se_campaign_id'
const THEME_KEY = 'hisab_se_theme'

export type ThemeMode = 'light' | 'dark'

export function loadCampaignId(): string | null {
  try {
    return window.localStorage.getItem(CAMPAIGN_ID_KEY)
  } catch {
    return null
  }
}

export function saveCampaignId(campaignId: string): void {
  try {
    window.localStorage.setItem(CAMPAIGN_ID_KEY, campaignId)
  } catch {
    // Ignore storage quota or privacy-mode errors
  }
}

export function clearCampaignId(): void {
  try {
    window.localStorage.removeItem(CAMPAIGN_ID_KEY)
  } catch {
    // Ignore storage errors
  }
}

export function loadThemePreference(): ThemeMode {
  try {
    const stored = window.localStorage.getItem(THEME_KEY)
    if (stored === 'light' || stored === 'dark') {
      return stored
    }
  } catch {
    // Ignore storage errors
  }
  if (
    typeof window !== 'undefined' &&
    window.matchMedia('(prefers-color-scheme: dark)').matches
  ) {
    return 'dark'
  }
  return 'light'
}

export function saveThemePreference(theme: ThemeMode): void {
  try {
    window.localStorage.setItem(THEME_KEY, theme)
  } catch {
    // Ignore storage errors
  }
}
