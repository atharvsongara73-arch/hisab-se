"""Full campaign results schemas covering trends, predictions, audits, and optimizer output."""

import uuid
from datetime import datetime

from pydantic import BaseModel

from app.schemas.common import AgentStatusEntry


class WeeklyForecastSchema(BaseModel):
    week_index: int
    week_start: str
    predicted_volume: float
    confidence_low: float
    confidence_high: float
    predicted_engagement_index: float


class TrendForecastSchema(BaseModel):
    topic: str
    trend_score: float
    brief_alignment_score: float
    growth_rate_pct: float
    momentum_label: str
    weekly_forecast: list[WeeklyForecastSchema]
    historical_post_count: int
    confidence_score: float
    is_synthetic: bool


class PredictionSchema(BaseModel):
    creator_id: uuid.UUID
    creator_handle: str
    model_version: str
    prediction_source: str
    predicted_views: float
    predicted_views_low: float
    predicted_views_high: float
    predicted_engagement: float
    predicted_engagement_low: float
    predicted_engagement_high: float
    predicted_engagement_rate: float
    trend_multiplier: float
    adjusted_expected_score: float
    is_synthetic: bool


class AuditResultSchema(BaseModel):
    creator_id: uuid.UUID
    creator_handle: str
    anomaly_score: float
    risk_level: str
    anomaly_flags: list[str]
    relevance_score: float
    relevance_label: str
    matched_topics: list[str]
    eligible_for_optimization: bool
    exclusion_reason: str | None = None


class ConstraintCheckSchema(BaseModel):
    constraint: str
    limit_value: str
    actual_value: str
    satisfied: bool


class AllocationSchema(BaseModel):
    creator_id: uuid.UUID
    handle: str
    display_name: str
    platform: str
    primary_category: str
    follower_count: int
    follower_tier: str
    post_count: int
    unit_cost_inr: int
    total_cost_inr: int
    budget_share_pct: float
    predicted_views_total: float
    predicted_engagement_total: float
    utility_score: float
    rationale: str


class OptimizationDetailSchema(BaseModel):
    solver_name: str
    solver_status: str
    budget_inr: int
    total_spend_inr: int
    remaining_budget_inr: int
    budget_utilization_pct: float
    selected_creator_count: int
    mega_creator_count: int
    total_posts: int
    total_predicted_views: float
    total_predicted_views_low: float
    total_predicted_views_high: float
    total_predicted_engagement: float
    total_predicted_engagement_low: float
    total_predicted_engagement_high: float
    objective_value: float
    solve_time_ms: int
    constraints_report: list[ConstraintCheckSchema]
    excluded_summary: dict[str, int]
    allocations: list[AllocationSchema]


class RunMetaSchema(BaseModel):
    run_id: uuid.UUID
    campaign_id: uuid.UUID
    status: str
    risk_mode: str
    strict_audit_filter: bool
    model_version: str | None
    contains_synthetic_data: bool
    disclaimer: str
    total_duration_ms: int
    started_at: datetime
    completed_at: datetime | None
    agent_statuses: dict[str, AgentStatusEntry]
    warnings: list[str]
    conflict_resolutions: list[dict]


class CampaignResultsResponse(BaseModel):
    run_meta: RunMetaSchema
    trend_forecasts: list[TrendForecastSchema]
    optimization: OptimizationDetailSchema
    predictions: list[PredictionSchema]
    audit_results: list[AuditResultSchema]
