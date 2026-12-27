import { mockApiClient } from './mockClient'
import { realApiClient } from './realClient'

export const IS_MOCK_MODE =
  String(import.meta.env.VITE_USE_MOCK ?? '').toLowerCase() === 'true'

// Single API client module used everywhere in the app.
// Both real and mock implementations share identical TypeScript types from src/types/api.ts.
export const apiClient = IS_MOCK_MODE ? mockApiClient : realApiClient
