// Exact TypeScript types derived from docs/API_CONTRACT.md (v1.0.0)
// and verified against backend/app/schemas/*.py.
// Do NOT invent fields outside the backend contract.

export type CampaignStatus = 'draft' | 'approved'

export type CreatorTier = 'nano' | 'micro' | 'mid' | 'macro' | 'mega'

export type RiskLevel = 'low' | 'medium' | 'high'

export type ChatRole = 'user' | 'assistant'

// ---- Error Envelope (Section 1) ----

export interface ErrorDetail {
  code: string
  message: string
  details: unknown | null
  request_id: string | null
}

export interface ErrorResponse {
  error: ErrorDetail
}

// ---- Planning Limits (Section 1) ----

export interface PlanningLimits {
  default_budget_inr: number
  max_posts_per_creator: number
  max_budget_share_per_creator: number
  min_creators: number
  max_mega_creators: number
  mega_creator_threshold: number
}

// ---- GET /api/health (Section 3.1) ----

export interface DatabaseHealth {
  status: string
  dialect: string
  error: string | null
}

export interface DatasetHealth {
  creators_count: number
  historical_posts_count: number
  contains_synthetic_data: boolean
}

export interface HealthResponse {
  status: string
  app_name: string
  version: string
  planner_mode: string
  is_mock_planner: boolean
  database: DatabaseHealth
  dataset: DatasetHealth
  planning_limits: PlanningLimits
}

// ---- GET /api/creators (Section 3.2) ----

export interface PaginationMeta {
  total: number
  limit: number
  offset: number
  has_more: boolean
}

export interface CreatorSummary {
  id: string
  handle: string
  display_name: string
  platform: string
  primary_category: string
  secondary_categories: string[]
  language: string
  region: string
  follower_count: number
  follower_tier: string
  cost_per_post_inr: number
  account_age_months: number
  post_count_history: number
  avg_views: number
  avg_engagement_rate: number
  is_synthetic: boolean
  data_source: string
}

export interface CreatorListMeta {
  contains_synthetic_data: boolean
}

export interface CreatorListResponse {
  items: CreatorSummary[]
  pagination: PaginationMeta
  meta: CreatorListMeta
}

export interface CreatorQueryParams {
  tier?: CreatorTier
  category?: string
  platform?: string
  min_followers?: number
  max_followers?: number
  search?: string
  sort_by?: 'follower_count' | 'cost_per_post_inr' | 'avg_engagement_rate' | 'avg_views'
  sort_order?: 'asc' | 'desc'
  limit?: number
  offset?: number
}

// ---- Campaigns (Sections 3.3 & 3.4) ----

export interface CampaignCreateRequest {
  brief_text: string
  budget?: number | null
}

export interface CampaignResponse {
  id: string
  brief_text: string
  budget: number
  status: CampaignStatus
  latest_plan_id: string | null
  approved_at: string | null
  planning_limits: PlanningLimits
  created_at: string
  updated_at: string
}

// ---- Canonical CampaignPlan (Section 2) ----

export interface ExpectedResult {
  metric: 'views'
  low: number
  mid: number
  high: number
}

export interface RiskAssessment {
  level: RiskLevel
  score: number
  summary: string
}

export interface PlannedCreator {
  creator_id: string
  name: string
  handle: string
  followers: number
  tier: CreatorTier
  posts: number
  unit_cost_inr: number
  cost: number
  expected_result: ExpectedResult
  risk: RiskAssessment
  reasons: string[]
  audit_flags: string[]
}

export interface RejectedCandidate {
  creator_id: string
  name: string
  handle: string
  followers: number
  tier: CreatorTier
  unit_cost_inr: number
  reason: string
  audit_flags: string[]
}

export interface AgentDisagreement {
  summary: string
  resolution: string
  reason: string
  agents_involved: string[]
}

export interface AgentAblationPlan {
  agent_removed: string
  total_cost_inr: number
  selected_creator_count: number
  expected_result_mid: number
  selected_creator_names: string[]
  delta_summary: string
}

export interface ConstraintRuleCheck {
  rule: string
  limit: string
  actual: string
  satisfied: boolean
}

export interface ConstraintCheck {
  all_satisfied: boolean
  budget_inr: number
  total_cost_inr: number
  remaining_budget_inr: number
  budget_utilization_pct: number
  rules: ConstraintRuleCheck[]
}

export interface LLMCost {
  model: string
  input_tokens: number
  output_tokens: number
  total_cost_usd: number
  is_mock: boolean
  llm_used?: boolean
}

export interface LatencyBreakdown {
  total_ms: number
  agent_ms: Record<string, number>
  llm_ms: number
  optimizer_ms: number
}

export interface SimilarCreatorRiskEntry {
  creator_id?: string
  name?: string
  followers?: number
  predicted_mid_views?: number
  trust_score?: number
  posts_assigned?: number
  audit_flags?: string[]
}

export interface SimilarCreatorsRiskExample {
  comparison_type?: string
  tier?: string
  lower_risk_creator?: SimilarCreatorRiskEntry
  higher_risk_creator?: SimilarCreatorRiskEntry
  explanation?: string
}

export interface PlanRequest {
  as_of_date?: string | null
}

export interface CampaignPlan {
  plan_id: string
  campaign_id: string
  version: number
  status: CampaignStatus
  is_mock: boolean
  llm_used?: boolean
  plan_as_of_date?: string | null
  disclaimer: string
  budget_inr: number
  total_cost_inr: number
  remaining_budget_inr: number
  expected_total: ExpectedResult
  selected_creators: PlannedCreator[]
  rejected_candidates: RejectedCandidate[]
  what_would_change_plan: string[]
  agent_disagreements: AgentDisagreement[]
  plan_without_each_agent: Record<string, AgentAblationPlan>
  constraint_check: ConstraintCheck
  llm_cost: LLMCost
  latency: LatencyBreakdown
  similar_creators_risk_example?: SimilarCreatorsRiskExample | null
  infeasibility_explanation?: string | null
  created_at: string
  approved_at: string | null
}

// ---- Chat, Results & Approve (Sections 3.6, 3.7, 3.8) ----

export interface ChatMessage {
  id: string
  role: ChatRole
  message: string
  is_mock: boolean
  plan_id: string | null
  created_at: string
}

export interface CampaignResultsResponse {
  campaign_id: string
  brief_text: string
  budget: number
  status: CampaignStatus
  is_mock: boolean
  plan: CampaignPlan
  chat_history: ChatMessage[]
}

export interface ChatRequest {
  message: string
}

export interface ChatResponse {
  campaign_id: string
  plan_id: string
  plan_version: number
  status: CampaignStatus
  is_mock: boolean
  llm_used?: boolean
  reply: string
  plan: CampaignPlan
  chat_history: ChatMessage[]
}

export interface ApproveResponse {
  campaign_id: string
  plan_id: string
  status: 'approved'
  approved_at: string
  is_mock: boolean
  message: string
  plan: CampaignPlan
}

// ---- Typed API Error Wrapper ----

export class ApiClientError extends Error {
  readonly status: number
  readonly code: string
  readonly details: unknown | null
  readonly requestId: string | null
  readonly isTimeout: boolean
  readonly isNetworkError: boolean

  constructor(params: {
    status: number
    code: string
    message: string
    details?: unknown | null
    requestId?: string | null
    isTimeout?: boolean
    isNetworkError?: boolean
  }) {
    super(params.message)
    this.name = 'ApiClientError'
    this.status = params.status
    this.code = params.code
    this.details = params.details ?? null
    this.requestId = params.requestId ?? null
    this.isTimeout = params.isTimeout ?? false
    this.isNetworkError = params.isNetworkError ?? false
  }
}
