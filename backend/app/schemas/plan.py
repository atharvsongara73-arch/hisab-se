"""Pydantic v2 schemas for campaign plans, chat turns, approvals, and planning limits."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class PlanningLimitsSchema(BaseModel):
    """Runtime planning constraints read strictly from server configuration."""

    default_budget_inr: int = Field(..., gt=0)
    max_posts_per_creator: int = Field(..., ge=1)
    max_budget_share_per_creator: float = Field(..., gt=0.0, le=1.0)
    min_creators: int = Field(..., ge=1)
    max_mega_creators: int = Field(..., ge=0)
    mega_creator_threshold: int = Field(..., ge=1)


class ExpectedResultSchema(BaseModel):
    metric: Literal["views"] = "views"
    low: float = Field(..., ge=0.0)
    mid: float = Field(..., ge=0.0)
    high: float = Field(..., ge=0.0)


class RiskAssessmentSchema(BaseModel):
    level: Literal["low", "medium", "high"]
    score: float = Field(..., ge=0.0, le=1.0)
    summary: str


class PlannedCreatorSchema(BaseModel):
    creator_id: str
    name: str
    handle: str
    followers: int = Field(..., ge=0)
    tier: Literal["nano", "micro", "mid", "macro", "mega"]
    posts: int = Field(..., ge=1)
    unit_cost_inr: int = Field(..., gt=0)
    cost: int = Field(..., gt=0)
    expected_result: ExpectedResultSchema
    risk: RiskAssessmentSchema
    reasons: list[str]
    audit_flags: list[str]


class RejectedCandidateSchema(BaseModel):
    creator_id: str
    name: str
    handle: str
    followers: int = Field(..., ge=0)
    tier: Literal["nano", "micro", "mid", "macro", "mega"]
    unit_cost_inr: int = Field(..., gt=0)
    reason: str
    audit_flags: list[str]


class AgentDisagreementSchema(BaseModel):
    summary: str
    resolution: str
    reason: str
    agents_involved: list[str]


class AgentAblationPlanSchema(BaseModel):
    agent_removed: str
    total_cost_inr: int = Field(..., ge=0)
    selected_creator_count: int = Field(..., ge=0)
    expected_result_mid: float = Field(..., ge=0.0)
    selected_creator_names: list[str]
    delta_summary: str


class ConstraintRuleCheckSchema(BaseModel):
    rule: str
    limit: str
    actual: str
    satisfied: bool


class ConstraintCheckSchema(BaseModel):
    all_satisfied: bool
    budget_inr: int = Field(..., gt=0)
    total_cost_inr: int = Field(..., ge=0)
    remaining_budget_inr: int = Field(..., ge=0)
    budget_utilization_pct: float = Field(..., ge=0.0, le=100.0)
    rules: list[ConstraintRuleCheckSchema]


class LLMCostSchema(BaseModel):
    model: str
    input_tokens: int = Field(..., ge=0)
    output_tokens: int = Field(..., ge=0)
    total_cost_usd: float = Field(..., ge=0.0)
    is_mock: bool = True
    llm_used: bool = False


class LatencyBreakdownSchema(BaseModel):
    total_ms: int = Field(..., ge=0)
    agent_ms: dict[str, int]
    llm_ms: int = Field(..., ge=0)
    optimizer_ms: int = Field(..., ge=0)


class PlanRequest(BaseModel):
    """Optional request body for POST /api/campaigns/{id}/plan."""

    as_of_date: datetime | None = Field(
        default=None,
        description=(
            "Optional ISO-8601 UTC planning cutoff date. "
            "Defaults to the dataset's latest published timestamp (+1s)."
        ),
    )


class CampaignPlanSchema(BaseModel):
    """Canonical plan payload returned by /plan, /results, /chat, and /approve."""

    plan_id: uuid.UUID
    campaign_id: uuid.UUID
    version: int = Field(..., ge=1)
    status: Literal["draft", "approved"]
    is_mock: bool
    llm_used: bool = False
    plan_as_of_date: datetime | None = None
    disclaimer: str
    budget_inr: int = Field(..., gt=0)
    total_cost_inr: int = Field(..., ge=0)
    remaining_budget_inr: int = Field(..., ge=0)
    expected_total: ExpectedResultSchema
    selected_creators: list[PlannedCreatorSchema]
    rejected_candidates: list[RejectedCandidateSchema]
    what_would_change_plan: list[str]
    agent_disagreements: list[AgentDisagreementSchema]
    plan_without_each_agent: dict[str, AgentAblationPlanSchema]
    constraint_check: ConstraintCheckSchema
    llm_cost: LLMCostSchema
    latency: LatencyBreakdownSchema
    similar_creators_risk_example: dict | None = None
    infeasibility_explanation: str | None = None
    created_at: datetime
    approved_at: datetime | None = None


class ChatMessageSchema(BaseModel):
    id: uuid.UUID
    role: Literal["user", "assistant"]
    message: str
    is_mock: bool
    plan_id: uuid.UUID | None = None
    created_at: datetime


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["Avoid 1M+ creators and spread the budget across mid-tier tech reviewers."],
    )


class ChatResponse(BaseModel):
    campaign_id: uuid.UUID
    plan_id: uuid.UUID
    plan_version: int
    status: Literal["draft", "approved"]
    is_mock: bool
    llm_used: bool = False
    reply: str
    plan: CampaignPlanSchema
    chat_history: list[ChatMessageSchema]


class ApproveResponse(BaseModel):
    campaign_id: uuid.UUID
    plan_id: uuid.UUID
    status: Literal["approved"]
    approved_at: datetime
    is_mock: bool
    message: str
    plan: CampaignPlanSchema


class CampaignResultsPayload(BaseModel):
    campaign_id: uuid.UUID
    brief_text: str
    budget: int
    status: Literal["draft", "approved"]
    is_mock: bool
    plan: CampaignPlanSchema
    chat_history: list[ChatMessageSchema]
