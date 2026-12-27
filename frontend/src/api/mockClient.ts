import {
  ApiClientError,
  type ApproveResponse,
  type CampaignCreateRequest,
  type CampaignPlan,
  type CampaignResponse,
  type CampaignResultsResponse,
  type ChatMessage,
  type ChatRequest,
  type ChatResponse,
  type CreatorListResponse,
  type CreatorQueryParams,
  type HealthResponse,
  type PlanRequest,
} from '../types/api'

// Mock client grounded strictly in the example JSON from docs/API_CONTRACT.md.
// Enabled ONLY when VITE_USE_MOCK=true. All responses carry is_mock: true.

const DEFAULT_LIMITS = {
  default_budget_inr: 1000000,
  max_posts_per_creator: 3,
  max_budget_share_per_creator: 0.35,
  min_creators: 4,
  max_mega_creators: 2,
  mega_creator_threshold: 1000000,
}

const CONTRACT_HEALTH: HealthResponse = {
  status: 'ok',
  app_name: 'HISAB SE API',
  version: '1.0.0',
  planner_mode: 'mock_stub',
  is_mock_planner: true,
  database: {
    status: 'connected',
    dialect: 'sqlite',
    error: null,
  },
  dataset: {
    creators_count: 307,
    historical_posts_count: 0,
    contains_synthetic_data: false,
  },
  planning_limits: DEFAULT_LIMITS,
}

const CONTRACT_CREATOR_LIST: CreatorListResponse = {
  items: [
    {
      id: 'c1a2b3c4-d5e6-4f70-8a9b-0c1d2e3f4a5b',
      handle: '@tech_reviewer_in',
      display_name: 'Tech Reviewer IN',
      platform: 'youtube',
      primary_category: 'technology',
      secondary_categories: ['gaming'],
      language: 'en',
      region: 'IN',
      follower_count: 480000,
      follower_tier: 'macro',
      cost_per_post_inr: 120000,
      account_age_months: 36.0,
      post_count_history: 108,
      avg_views: 64200.5,
      avg_engagement_rate: 0.0412,
      is_synthetic: false,
      data_source: 'youtube_api',
    },
  ],
  pagination: {
    total: 307,
    limit: 50,
    offset: 0,
    has_more: true,
  },
  meta: {
    contains_synthetic_data: false,
  },
}

// Base plan taken verbatim from Section 3.5 of docs/API_CONTRACT.md (with is_mock: true).
function buildContractMockPlan(campaignId: string, budgetInr: number, version: number): CampaignPlan {
  const now = new Date().toISOString()
  return {
    plan_id: version === 1 ? 'a7d1c922-91ab-4f0c-8d12-fedcba987654' : 'b8e2da33-02bc-4e1d-9f23-abcdef012345',
    campaign_id: campaignId,
    version,
    status: 'draft',
    is_mock: true,
    llm_used: false,
    plan_as_of_date: '2026-12-25T18:40:47Z',
    disclaimer:
      'MOCK DATA from docs/API_CONTRACT.md example JSON (VITE_USE_MOCK=true). Real backend is not connected.',
    budget_inr: budgetInr,
    total_cost_inr: 960000,
    remaining_budget_inr: Math.max(0, budgetInr - 960000),
    expected_total: { metric: 'views', low: 491760.0, mid: 683000.0, high: 894730.0 },
    selected_creators: [
      {
        creator_id: 'mock-c-01',
        name: 'Mock Tech Guru India',
        handle: '@mock_tech_guru',
        followers: 1850000,
        tier: 'mega',
        posts: 1,
        unit_cost_inr: 300000,
        cost: 300000,
        expected_result: { metric: 'views', low: 104400.0, mid: 145000.0, high: 189950.0 },
        risk: {
          level: 'low',
          score: 0.14,
          summary: 'Consistent historical upload cadence (mock)',
        },
        reasons: [
          'MOCK selection: 1 post(s) at INR 300,000/post (mega tier).',
          'Simulated relevance to brief keywords and target audience (is_mock=true).',
        ],
        audit_flags: ['is_mock_data'],
      },
    ],
    rejected_candidates: [
      {
        creator_id: 'mock-c-10',
        name: 'Mock Mega Viral Clips',
        handle: '@mock_viral_clips',
        followers: 2400000,
        tier: 'mega',
        unit_cost_inr: 300000,
        reason: 'Excluded by mock auditor: Flagged for abnormal view spikes (mock)',
        audit_flags: ['mock_anomaly_detected', 'high_risk_excluded'],
      },
    ],
    what_would_change_plan: [
      'MOCK: Real trained Influencer Intel model outputs replacing this stub may reshuffle mid- vs macro-tier post counts.',
    ],
    agent_disagreements: [
      {
        summary:
          'MOCK: Influencer Intel projected strong reach for a rejected high-risk creator, while Campaign Auditor flagged anomalous engagement.',
        resolution: 'Excluded flagged creator from the portfolio (Auditor prioritized).',
        reason:
          'MOCK resolution: Protecting campaign integrity takes precedence over raw predicted views until real LLM disagreement settlement is integrated.',
        agents_involved: ['influencer_intel', 'campaign_auditor'],
      },
    ],
    plan_without_each_agent: {
      trend_scout: {
        agent_removed: 'trend_scout',
        total_cost_inr: 960000,
        selected_creator_count: 6,
        expected_result_mid: 642020.0,
        selected_creator_names: ['Mock Tech Guru India'],
        delta_summary:
          'MOCK: Removing Trend Scout drops simulated topic-momentum weighting (~-6% expected views).',
      },
      influencer_intel: {
        agent_removed: 'influencer_intel',
        total_cost_inr: 520000,
        selected_creator_count: 4,
        expected_result_mid: 553230.0,
        selected_creator_names: ['Mock Tech Guru India'],
        delta_summary:
          'MOCK: Falling back to naive follower-count ranking reduces simulated efficiency (~-19%).',
      },
      campaign_auditor: {
        agent_removed: 'campaign_auditor',
        total_cost_inr: 960000,
        selected_creator_count: 7,
        expected_result_mid: 730810.0,
        selected_creator_names: ['Mock Tech Guru India', 'Mock Mega Viral Clips'],
        delta_summary:
          'MOCK: Removing Auditor admits flagged high-risk creators, inflating nominal views with higher fraud risk.',
      },
    },
    constraint_check: {
      all_satisfied: budgetInr >= 960000,
      budget_inr: budgetInr,
      total_cost_inr: 960000,
      remaining_budget_inr: Math.max(0, budgetInr - 960000),
      budget_utilization_pct: 96.0,
      rules: [
        {
          rule: 'total_budget_cap',
          limit: `<= INR ${budgetInr.toLocaleString('en-IN')}`,
          actual: 'INR 960,000',
          satisfied: budgetInr >= 960000,
        },
        { rule: 'min_creators', limit: '>= 4', actual: '6', satisfied: true },
        { rule: 'max_mega_creators_1m_plus', limit: '<= 2', actual: '1', satisfied: true },
        { rule: 'max_posts_per_creator', limit: '<= 3', actual: '3', satisfied: true },
        {
          rule: 'max_budget_share_per_creator',
          limit: '<= 35% (INR 350,000)',
          actual: 'INR 300,000 (30.00%)',
          satisfied: true,
        },
      ],
    },
    llm_cost: {
      model: 'mock-stub-no-llm',
      input_tokens: 0,
      output_tokens: 0,
      total_cost_usd: 0.0,
      is_mock: true,
      llm_used: false,
    },
    latency: {
      total_ms: 14,
      agent_ms: { trend_scout: 3, influencer_intel: 4, campaign_auditor: 3 },
      llm_ms: 0,
      optimizer_ms: 4,
    },
    similar_creators_risk_example: null,
    infeasibility_explanation: null,
    created_at: now,
    approved_at: null,
  }
}

interface StoredMockCampaign {
  campaign: CampaignResponse
  plan: CampaignPlan | null
  chatHistory: ChatMessage[]
}

const mockStore = new Map<string, StoredMockCampaign>()

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => window.setTimeout(resolve, ms))
}

function getOrThrow(campaignId: string): StoredMockCampaign {
  const entry = mockStore.get(campaignId)
  if (!entry) {
    throw new ApiClientError({
      status: 404,
      code: 'CAMPAIGN_NOT_FOUND',
      message: `Campaign '${campaignId}' was not found.`,
      requestId: 'req_mock_404',
    })
  }
  return entry
}

export const mockApiClient = {
  getApiBaseUrl: () => 'mock://docs-api-contract',

  async getHealth(): Promise<HealthResponse> {
    await delay(200)
    return CONTRACT_HEALTH
  },

  async getCreators(_params?: CreatorQueryParams): Promise<CreatorListResponse> {
    await delay(150)
    return CONTRACT_CREATOR_LIST
  },

  async createCampaign(body: CampaignCreateRequest): Promise<CampaignResponse> {
    await delay(200)
    const now = new Date().toISOString()
    const id = '8f2e7a10-1b2c-4d3e-8f90-1234567890ab'
    const campaign: CampaignResponse = {
      id,
      brief_text: body.brief_text,
      budget: body.budget ?? DEFAULT_LIMITS.default_budget_inr,
      status: 'draft',
      latest_plan_id: null,
      approved_at: null,
      planning_limits: DEFAULT_LIMITS,
      created_at: now,
      updated_at: now,
    }
    mockStore.set(id, { campaign, plan: null, chatHistory: [] })
    return campaign
  },

  async getCampaign(campaignId: string): Promise<CampaignResponse> {
    await delay(120)
    return getOrThrow(campaignId).campaign
  },

  async generatePlan(campaignId: string, _body?: PlanRequest): Promise<CampaignPlan> {
    await delay(1600)
    const entry = getOrThrow(campaignId)
    const nextVersion = entry.plan ? entry.plan.version + 1 : 1
    const plan = buildContractMockPlan(campaignId, entry.campaign.budget, nextVersion)
    entry.plan = plan
    entry.campaign = {
      ...entry.campaign,
      status: 'draft',
      latest_plan_id: plan.plan_id,
      approved_at: null,
      updated_at: plan.created_at,
    }
    return plan
  },

  async getResults(campaignId: string): Promise<CampaignResultsResponse> {
    await delay(150)
    const entry = getOrThrow(campaignId)
    if (!entry.plan) {
      throw new ApiClientError({
        status: 404,
        code: 'PLAN_NOT_FOUND',
        message: `No plan exists yet for campaign '${campaignId}'.`,
        requestId: 'req_mock_plan_404',
      })
    }
    return {
      campaign_id: campaignId,
      brief_text: entry.campaign.brief_text,
      budget: entry.campaign.budget,
      status: entry.campaign.status,
      is_mock: true,
      plan: entry.plan,
      chat_history: entry.chatHistory,
    }
  },

  async sendChat(campaignId: string, body: ChatRequest): Promise<ChatResponse> {
    await delay(500)
    const entry = getOrThrow(campaignId)
    if (!entry.plan) {
      throw new ApiClientError({
        status: 404,
        code: 'PLAN_NOT_FOUND',
        message: `No plan exists yet for campaign '${campaignId}'.`,
        requestId: 'req_mock_plan_404',
      })
    }

    const now = new Date().toISOString()
    const nextVersion = entry.plan.version + 1
    const updatedPlan: CampaignPlan = {
      ...buildContractMockPlan(campaignId, entry.campaign.budget, nextVersion),
      status: 'draft',
      approved_at: null,
    }

    const userMsg: ChatMessage = {
      id: `mock-u-${Date.now()}`,
      role: 'user',
      message: body.message,
      is_mock: true,
      plan_id: entry.plan.plan_id,
      created_at: now,
    }
    const assistantMsg: ChatMessage = {
      id: `mock-a-${Date.now() + 1}`,
      role: 'assistant',
      message: `MOCK REPLY (is_mock=true): Contract example payload returned for "${body.message}". Connect a real backend (VITE_USE_MOCK=false) for live ML + OR-Tools optimization.`,
      is_mock: true,
      plan_id: updatedPlan.plan_id,
      created_at: now,
    }

    entry.plan = updatedPlan
    entry.campaign = {
      ...entry.campaign,
      status: 'draft',
      latest_plan_id: updatedPlan.plan_id,
      approved_at: null,
      updated_at: now,
    }
    entry.chatHistory = [...entry.chatHistory, userMsg, assistantMsg]

    return {
      campaign_id: campaignId,
      plan_id: updatedPlan.plan_id,
      plan_version: updatedPlan.version,
      status: 'draft',
      is_mock: true,
      llm_used: false,
      reply: assistantMsg.message,
      plan: updatedPlan,
      chat_history: entry.chatHistory,
    }
  },

  async approvePlan(campaignId: string): Promise<ApproveResponse> {
    await delay(250)
    const entry = getOrThrow(campaignId)
    if (!entry.plan) {
      throw new ApiClientError({
        status: 404,
        code: 'PLAN_NOT_FOUND',
        message: `No plan exists yet for campaign '${campaignId}'.`,
        requestId: 'req_mock_plan_404',
      })
    }

    const approvedAt = new Date().toISOString()
    const approvedPlan: CampaignPlan = {
      ...entry.plan,
      status: 'approved',
      approved_at: approvedAt,
    }
    entry.plan = approvedPlan
    entry.campaign = {
      ...entry.campaign,
      status: 'approved',
      approved_at: approvedAt,
      updated_at: approvedAt,
    }

    return {
      campaign_id: campaignId,
      plan_id: approvedPlan.plan_id,
      status: 'approved',
      approved_at: approvedAt,
      is_mock: true,
      message: 'Campaign plan approved successfully.',
      plan: approvedPlan,
    }
  },
}
