# HISAB SE — Frontend Integration API Contract

**Version:** `1.0.0`  
**Base URL (local dev):** `http://localhost:8000`  
**Interactive Docs:** `GET /docs` (Swagger UI), `GET /redoc` (ReDoc), `GET /openapi.json`  
**Architecture:** Synchronous FastAPI + SQLAlchemy (`sqlite:///./hisab_se.db` by default; PostgreSQL optional via `DATABASE_URL`). No Celery or Redis.  
**CORS:** Configurable via `CORS_ORIGINS` (comma-separated). Default: `http://localhost:5173`. Exposed response header: `X-Request-ID`.

> **PLANNER STATUS (`is_mock: false` by default):** `POST /api/campaigns/{id}/plan` and `POST /api/campaigns/{id}/chat` now run the real trained ML agents (**Influencer Intel**, **Trend Scout**, **Campaign Auditor**), the **OR-Tools CP-SAT** optimizer, and the narrowly scoped **Gemini LLM** layer (`services/llm.py`, with deterministic fallback if `GEMINI_API_KEY` is unset, times out after `LLM_TIMEOUT_SECONDS` [default `12`s], or returns HTTP `5xx`). All existing schema field names remain unchanged; additive fields are: optional `PlanRequest { as_of_date? }` on `/plan`, `plan_as_of_date` echoed on `CampaignPlan`, `llm_used` on `CampaignPlan` / `LLMCost` / `ChatResponse`, and optional `similar_creators_risk_example` and `infeasibility_explanation`. Setting `PLANNER_MODE=mock_stub` reverts to the stub (`is_mock: true`).

---

## 1. Conventions, Types & Error Format

- **Currency:** Exact integer **INR** (`₹`). Example: `1000000` = `₹10,00,000`.
- **Timestamps:** ISO-8601 UTC string (`"2026-12-26T00:45:00Z"`).
- **IDs:** UUID v4 strings (`"8f2e7a10-1b2c-4d3e-8f90-1234567890ab"`).
- **Request Tracing:** Optional `X-Request-ID` request header is echoed back in every response header and error envelope.

### Configurable Planning Limits (Env Vars, Never Hardcoded)
Returned live in `GET /api/health`, `POST /api/campaigns`, and `GET /api/campaigns/{id}`:

| Env Var | Field in `planning_limits` | Default | Meaning |
| --- | --- | ---: | --- |
| `FIXED_BUDGET_INR` | `default_budget_inr` | `1000000` | Default campaign budget (INR) |
| `MAX_POSTS_PER_CREATOR` | `max_posts_per_creator` | `3` | Max posts assigned to one creator |
| `MAX_BUDGET_SHARE_PER_CREATOR` | `max_budget_share_per_creator` | `0.35` | Max fraction of budget per creator (`35%`) |
| `MIN_CREATORS` | `min_creators` | `4` | Minimum creators in a plan |
| `MAX_MEGA_CREATORS` | `max_mega_creators` | `2` | Maximum creators with `>= mega_creator_threshold` followers |
| `MEGA_CREATOR_THRESHOLD` | `mega_creator_threshold` | `1000000` | Follower cutoff for mega tier (`1M+`) |

### Follower-Tier Rate Card (INR / post)
| `tier` | Followers | `unit_cost_inr` |
| --- | --- | ---: |
| `nano` | `0 – 9,999` | `5000` |
| `micro` | `10,000 – 49,999` | `12000` |
| `mid` | `50,000 – 249,999` | `40000` |
| `macro` | `250,000 – 999,999` | `120000` |
| `mega` | `>= 1,000,000` | `300000` |

### Standard Error Envelope (`4xx` / `5xx`)
All error responses share this exact JSON shape:

```json
{
  "error": {
    "code": "CAMPAIGN_NOT_FOUND",
    "message": "Campaign '8f2e7a10-1b2c-4d3e-8f90-1234567890ab' was not found.",
    "details": null,
    "request_id": "req_9c4a1d2b3e5f"
  }
}
```

| Field | Type | Description |
| --- | --- | --- |
| `error.code` | `string` | Machine-readable error code |
| `error.message` | `string` | Human-readable error message |
| `error.details` | `any \| null` | Validation details array on `422 VALIDATION_ERROR`, else `null` |
| `error.request_id` | `string \| null` | Correlation ID matching `X-Request-ID` header |

### Status & Error Codes
| HTTP Status | `error.code` | Meaning |
| --- | --- | --- |
| `200` | — | Success (`GET`, `/plan`, `/chat`, `/approve`) |
| `201` | — | Campaign created (`POST /api/campaigns`) |
| `404` | `CAMPAIGN_NOT_FOUND` | Unknown `campaign_id` |
| `404` | `PLAN_NOT_FOUND` | `/results`, `/chat`, or `/approve` called before `/plan` |
| `404` | `NOT_FOUND` | Unknown route |
| `422` | `VALIDATION_ERROR` | Request body, query param, or UUID validation failed |
| `500` | `INTERNAL_SERVER_ERROR` | Unexpected server error |

---

## 2. Canonical `CampaignPlan` Object Schema

Returned directly by `POST /api/campaigns/{id}/plan`, and nested under `plan` in `GET /results`, `POST /chat`, and `POST /approve`:

| Field | Type | Description |
| --- | --- | --- |
| `plan_id` | `uuid` | Unique ID of this plan version |
| `campaign_id` | `uuid` | Owning campaign ID |
| `version` | `int` | Monotonic version (`1`, `2`, ...) incremented on `/plan` or `/chat` |
| `status` | `"draft" \| "approved"` | Lifecycle state (`draft` until `/approve` is called) |
| `is_mock` | `bool` | `true` for `planner_stub.py` responses; `false` when real planner runs |
| `llm_used` | `bool` | `true` only when Gemini served the turn without timeout/5xx/error fallback (default `false`) |
| `plan_as_of_date` | `datetime \| null` | ISO-8601 UTC cutoff date used for planning (defaults to dataset latest timestamp `+1s`) |
| `disclaimer` | `string` | Provenance/mock notice |
| `budget_inr` | `int` | Campaign budget (INR) |
| `total_cost_inr` | `int` | Sum of `selected_creators[].cost` |
| `remaining_budget_inr` | `int` | `budget_inr - total_cost_inr` |
| `expected_total` | `ExpectedResult` | `{ metric: "views", low: float, mid: float, high: float }` |
| `selected_creators` | `PlannedCreator[]` | Selected creator allocations (see below) |
| `rejected_candidates` | `RejectedCandidate[]` | Excluded candidates with reasons & `audit_flags` |
| `what_would_change_plan` | `string[]` | Concrete data/policy changes that would alter the plan |
| `agent_disagreements` | `AgentDisagreement[]` | `{ summary, resolution, reason, agents_involved[] }` |
| `plan_without_each_agent` | `Record<string, AgentAblationPlan>` | Keyed by `trend_scout`, `influencer_intel`, `campaign_auditor` |
| `constraint_check` | `ConstraintCheck` | `{ all_satisfied, budget_inr, total_cost_inr, remaining_budget_inr, budget_utilization_pct, rules[] }` |
| `llm_cost` | `LLMCost` | `{ model, input_tokens, output_tokens, total_cost_usd, is_mock, llm_used }` |
| `latency` | `LatencyBreakdown` | `{ total_ms, agent_ms: Record<string,int>, llm_ms, optimizer_ms }` |
| `created_at` | `datetime` | ISO-8601 UTC timestamp |
| `approved_at` | `datetime \| null` | Set when `POST /approve` succeeds |

**`PlannedCreator`:** `{ creator_id: string, name: string, handle: string, followers: int, tier: "nano"|"micro"|"mid"|"macro"|"mega", posts: int, unit_cost_inr: int, cost: int, expected_result: { metric: "views", low: float, mid: float, high: float }, risk: { level: "low"|"medium"|"high", score: float, summary: string }, reasons: string[], audit_flags: string[] }`

**`RejectedCandidate`:** `{ creator_id: string, name: string, handle: string, followers: int, tier: string, unit_cost_inr: int, reason: string, audit_flags: string[] }`

**`AgentAblationPlan`:** `{ agent_removed: string, total_cost_inr: int, selected_creator_count: int, expected_result_mid: float, selected_creator_names: string[], delta_summary: string }`

---

## 3. Endpoints

### 3.1 `GET /api/health`
Check API health, SQLAlchemy dialect (`sqlite` or `postgresql`), dataset counts, planner mode, and active config limits.

**Status:** `200 OK`

```json
{
  "status": "ok",
  "app_name": "HISAB SE API",
  "version": "1.0.0",
  "planner_mode": "mock_stub",
  "is_mock_planner": true,
  "database": {
    "status": "connected",
    "dialect": "sqlite",
    "error": null
  },
  "dataset": {
    "creators_count": 0,
    "historical_posts_count": 0,
    "contains_synthetic_data": false
  },
  "planning_limits": {
    "default_budget_inr": 1000000,
    "max_posts_per_creator": 3,
    "max_budget_share_per_creator": 0.35,
    "min_creators": 4,
    "max_mega_creators": 2,
    "mega_creator_threshold": 1000000
  }
}
```

---

### 3.2 `GET /api/creators`
List creators with optional filtering, sorting, and pagination.

**Query Parameters:**
| Param | Type | Default | Constraints |
| --- | --- | --- | --- |
| `tier` | `string \| null` | `null` | `nano`, `micro`, `mid`, `macro`, `mega` |
| `category` | `string \| null` | `null` | max 64 chars |
| `platform` | `string \| null` | `null` | max 32 chars |
| `min_followers` | `int \| null` | `null` | `>= 0` |
| `max_followers` | `int \| null` | `null` | `>= 0` |
| `search` | `string \| null` | `null` | case-insensitive handle/name/category match |
| `sort_by` | `string` | `follower_count` | `follower_count`, `cost_per_post_inr`, `avg_engagement_rate`, `avg_views` |
| `sort_order` | `string` | `desc` | `asc`, `desc` |
| `limit` | `int` | `50` | `1 – 200` |
| `offset` | `int` | `0` | `>= 0` |

**Status:** `200 OK`

```json
{
  "items": [
    {
      "id": "c1a2b3c4-d5e6-4f70-8a9b-0c1d2e3f4a5b",
      "handle": "@tech_reviewer_in",
      "display_name": "Tech Reviewer IN",
      "platform": "youtube",
      "primary_category": "technology",
      "secondary_categories": ["gaming"],
      "language": "en",
      "region": "IN",
      "follower_count": 480000,
      "follower_tier": "macro",
      "cost_per_post_inr": 120000,
      "account_age_months": 36.0,
      "post_count_history": 108,
      "avg_views": 64200.5,
      "avg_engagement_rate": 0.0412,
      "is_synthetic": false,
      "data_source": "youtube_api"
    }
  ],
  "pagination": {
    "total": 307,
    "limit": 50,
    "offset": 0,
    "has_more": true
  },
  "meta": {
    "contains_synthetic_data": false
  }
}
```
*(When no creators are seeded yet in the local SQLite skeleton DB, `items` is `[]` and `pagination.total` is `0`.)*

---

### 3.3 `POST /api/campaigns`
Create a draft campaign from `{brief_text, budget}`.

**Request Body:**
| Field | Type | Required | Constraints |
| --- | --- | --- | --- |
| `brief_text` | `string` | yes | 10–4000 chars (non-whitespace) |
| `budget` | `int \| null` | no | `> 0` INR; defaults to configured `FIXED_BUDGET_INR` |

```json
{
  "brief_text": "Launch our AI noise-cancelling earbuds for Indian gamers and tech enthusiasts across YouTube.",
  "budget": 1000000
}
```

**Status:** `201 Created`

```json
{
  "id": "8f2e7a10-1b2c-4d3e-8f90-1234567890ab",
  "brief_text": "Launch our AI noise-cancelling earbuds for Indian gamers and tech enthusiasts across YouTube.",
  "budget": 1000000,
  "status": "draft",
  "latest_plan_id": null,
  "approved_at": null,
  "planning_limits": {
    "default_budget_inr": 1000000,
    "max_posts_per_creator": 3,
    "max_budget_share_per_creator": 0.35,
    "min_creators": 4,
    "max_mega_creators": 2,
    "mega_creator_threshold": 1000000
  },
  "created_at": "2026-12-26T00:45:00Z",
  "updated_at": "2026-12-26T00:45:00Z"
}
```

---

### 3.4 `GET /api/campaigns/{campaign_id}`
Fetch campaign metadata, lifecycle status (`"draft"` or `"approved"`), `latest_plan_id`, `approved_at`, and active `planning_limits`.

**Status:** `200 OK` (returns same schema as `POST /api/campaigns`)  
**Errors:** `404 CAMPAIGN_NOT_FOUND`, `422 VALIDATION_ERROR`

---

### 3.5 `POST /api/campaigns/{campaign_id}/plan`
Generate and persist a versioned draft plan using the real planner by default (`"is_mock": false`), or the stub if `PLANNER_MODE=mock_stub`.

**Request Body:** optional JSON (empty body or `{}` uses the dataset's latest published timestamp `+1s`)  
```json
{
  "as_of_date": "2026-12-25T18:40:47Z"
}
```
- `as_of_date`: `datetime | null`, optional ISO-8601 UTC cutoff date.

**Status:** `200 OK`

```json
{
  "plan_id": "a7d1c922-91ab-4f0c-8d12-fedcba987654",
  "campaign_id": "8f2e7a10-1b2c-4d3e-8f90-1234567890ab",
  "version": 1,
  "status": "draft",
  "is_mock": false,
  "llm_used": false,
  "plan_as_of_date": "2026-12-25T18:40:47Z",
  "disclaimer": "Real ML + OR-Tools CP-SAT plan powered by trained YouTube Data API v3 models (Influencer Intel, Trend Scout, Campaign Auditor).",
  "budget_inr": 1000000,
  "total_cost_inr": 960000,
  "remaining_budget_inr": 40000,
  "expected_total": { "metric": "views", "low": 491760.0, "mid": 683000.0, "high": 894730.0 },
  "selected_creators": [
    {
      "creator_id": "mock-c-01",
      "name": "Mock Tech Guru India",
      "handle": "@mock_tech_guru",
      "followers": 1850000,
      "tier": "mega",
      "posts": 1,
      "unit_cost_inr": 300000,
      "cost": 300000,
      "expected_result": { "metric": "views", "low": 104400.0, "mid": 145000.0, "high": 189950.0 },
      "risk": { "level": "low", "score": 0.14, "summary": "Consistent historical upload cadence (mock)" },
      "reasons": [
        "MOCK selection: 1 post(s) at INR 300,000/post (mega tier).",
        "Simulated relevance to brief keywords and target audience (is_mock=true)."
      ],
      "audit_flags": ["is_mock_data"]
    }
  ],
  "rejected_candidates": [
    {
      "creator_id": "mock-c-10",
      "name": "Mock Mega Viral Clips",
      "handle": "@mock_viral_clips",
      "followers": 2400000,
      "tier": "mega",
      "unit_cost_inr": 300000,
      "reason": "Excluded by mock auditor: Flagged for abnormal view spikes (mock)",
      "audit_flags": ["mock_anomaly_detected", "high_risk_excluded"]
    }
  ],
  "what_would_change_plan": [
    "MOCK: Real trained Influencer Intel model outputs replacing this stub may reshuffle mid- vs macro-tier post counts."
  ],
  "agent_disagreements": [
    {
      "summary": "MOCK: Influencer Intel projected strong reach for a rejected high-risk creator, while Campaign Auditor flagged anomalous engagement.",
      "resolution": "Excluded flagged creator from the portfolio (Auditor prioritized).",
      "reason": "MOCK resolution: Protecting campaign integrity takes precedence over raw predicted views until real LLM disagreement settlement is integrated.",
      "agents_involved": ["influencer_intel", "campaign_auditor"]
    }
  ],
  "plan_without_each_agent": {
    "trend_scout": {
      "agent_removed": "trend_scout",
      "total_cost_inr": 960000,
      "selected_creator_count": 6,
      "expected_result_mid": 642020.0,
      "selected_creator_names": ["Mock Tech Guru India"],
      "delta_summary": "MOCK: Removing Trend Scout drops simulated topic-momentum weighting (~-6% expected views)."
    },
    "influencer_intel": {
      "agent_removed": "influencer_intel",
      "total_cost_inr": 520000,
      "selected_creator_count": 4,
      "expected_result_mid": 553230.0,
      "selected_creator_names": ["Mock Tech Guru India"],
      "delta_summary": "MOCK: Falling back to naive follower-count ranking reduces simulated efficiency (~-19%)."
    },
    "campaign_auditor": {
      "agent_removed": "campaign_auditor",
      "total_cost_inr": 960000,
      "selected_creator_count": 7,
      "expected_result_mid": 730810.0,
      "selected_creator_names": ["Mock Tech Guru India", "Mock Mega Viral Clips"],
      "delta_summary": "MOCK: Removing Auditor admits flagged high-risk creators, inflating nominal views with higher fraud risk."
    }
  },
  "constraint_check": {
    "all_satisfied": true,
    "budget_inr": 1000000,
    "total_cost_inr": 960000,
    "remaining_budget_inr": 40000,
    "budget_utilization_pct": 96.0,
    "rules": [
      { "rule": "total_budget_cap", "limit": "<= INR 1,000,000", "actual": "INR 960,000", "satisfied": true },
      { "rule": "min_creators", "limit": ">= 4", "actual": "6", "satisfied": true },
      { "rule": "max_mega_creators_1m_plus", "limit": "<= 2", "actual": "1", "satisfied": true },
      { "rule": "max_posts_per_creator", "limit": "<= 3", "actual": "3", "satisfied": true },
      { "rule": "max_budget_share_per_creator", "limit": "<= 35% (INR 350,000)", "actual": "INR 300,000 (30.00%)", "satisfied": true }
    ]
  },
  "llm_cost": {
    "model": "mock-stub-no-llm",
    "input_tokens": 0,
    "output_tokens": 0,
    "total_cost_usd": 0.0,
    "is_mock": true
  },
  "latency": {
    "total_ms": 14,
    "agent_ms": { "trend_scout": 3, "influencer_intel": 4, "campaign_auditor": 3 },
    "llm_ms": 0,
    "optimizer_ms": 4
  },
  "created_at": "2026-12-26T00:45:05Z",
  "approved_at": null
}
```
**Errors:** `404 CAMPAIGN_NOT_FOUND`

---

### 3.6 `GET /api/campaigns/{campaign_id}/results`
Return the latest persisted plan and full manager chat history.

**Status:** `200 OK`

```json
{
  "campaign_id": "8f2e7a10-1b2c-4d3e-8f90-1234567890ab",
  "brief_text": "Launch our AI noise-cancelling earbuds for Indian gamers and tech enthusiasts across YouTube.",
  "budget": 1000000,
  "status": "draft",
  "is_mock": true,
  "plan": { "...": "Full CampaignPlan object (same schema as Section 3.5)" },
  "chat_history": [
    {
      "id": "11111111-2222-3333-4444-555555555555",
      "role": "user",
      "message": "Avoid 1M+ creators and focus on mid-tier reviewers.",
      "is_mock": true,
      "plan_id": "a7d1c922-91ab-4f0c-8d12-fedcba987654",
      "created_at": "2026-12-26T00:46:00Z"
    }
  ]
}
```
**Errors:** `404 CAMPAIGN_NOT_FOUND`, `404 PLAN_NOT_FOUND`

---

### 3.7 `POST /api/campaigns/{campaign_id}/chat`
Submit a manager follow-up message to explain or adjust the plan (creates a new `draft` plan version and appends both `user` and `assistant` turns to `chat_history`; falls back deterministically within ~15s if Gemini times out or returns `5xx`, setting `llm_used: false`).

**Request Body:**
```json
{
  "message": "Avoid 1M+ creators and focus on smaller mid-tier reviewers."
}
```
- `message`: `string`, required, 1–2000 chars.

**Status:** `200 OK`

```json
{
  "campaign_id": "8f2e7a10-1b2c-4d3e-8f90-1234567890ab",
  "plan_id": "b8e2da33-02bc-4e1d-9f23-abcdef012345",
  "plan_version": 2,
  "status": "draft",
  "is_mock": false,
  "llm_used": false,
  "reply": "Updated plan v2: ...",
  "plan": { "...": "Updated CampaignPlan object (version 2, status='draft', is_mock=false, llm_used=false)" },
  "chat_history": [
    { "id": "...", "role": "user", "message": "Avoid 1M+ creators and focus on smaller mid-tier reviewers.", "is_mock": true, "plan_id": "a7d1c922-...", "created_at": "2026-12-26T00:46:00Z" },
    { "id": "...", "role": "assistant", "message": "MOCK REPLY (is_mock=true): ...", "is_mock": true, "plan_id": "b8e2da33-...", "created_at": "2026-12-26T00:46:00Z" }
  ]
}
```
**Errors:** `404 CAMPAIGN_NOT_FOUND`, `404 PLAN_NOT_FOUND`, `422 VALIDATION_ERROR`

---

### 3.8 `POST /api/campaigns/{campaign_id}/approve`
Transition the latest draft plan and campaign `status` to `"approved"`. Idempotent if already approved.

**Request Body:** none  
**Status:** `200 OK`

```json
{
  "campaign_id": "8f2e7a10-1b2c-4d3e-8f90-1234567890ab",
  "plan_id": "b8e2da33-02bc-4e1d-9f23-abcdef012345",
  "status": "approved",
  "approved_at": "2026-12-26T00:47:12Z",
  "is_mock": true,
  "message": "Campaign plan approved successfully.",
  "plan": { "...": "Full CampaignPlan object (status='approved', approved_at set)" }
}
```
**Errors:** `404 CAMPAIGN_NOT_FOUND`, `404 PLAN_NOT_FOUND`

---

## 4. Recommended Frontend Integration Flow
1. `GET /api/health` → confirm API connectivity, `is_mock_planner`, and `planning_limits`.
2. `GET /api/creators` → populate creator browser (handles empty list cleanly before DB seeding).
3. `POST /api/campaigns` `{brief_text, budget}` → save returned `id`.
4. `POST /api/campaigns/{id}/plan` → render draft plan (`is_mock` banner, creator rows, `rejected_candidates`, `agent_disagreements`, `plan_without_each_agent`, `constraint_check`, `llm_cost`, `latency`).
5. Optional iteration: `POST /api/campaigns/{id}/chat` `{message}` → update displayed plan + chat thread (resets `status` to `"draft"`).
6. Finalize: `POST /api/campaigns/{id}/approve` → lock UI badge to `"approved"`.
7. On page reload: `GET /api/campaigns/{id}` and `GET /api/campaigns/{id}/results`.
