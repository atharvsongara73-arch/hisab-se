"""Dataclasses defining optimizer inputs, configuration, constraints, and solutions."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.core.constants import (
    DEFAULT_FIXED_BUDGET_INR,
    DEFAULT_MAX_BUDGET_SHARE_PER_CREATOR,
    DEFAULT_MAX_MEGA_CREATORS,
    DEFAULT_MAX_POSTS_PER_CREATOR,
    DEFAULT_MEGA_CREATOR_THRESHOLD,
    DEFAULT_MIN_CREATORS,
    CampaignObjective,
    RiskMode,
)


@dataclass(frozen=True)
class OptimizerConfig:
    """Hard constraints and scoring parameters for budget optimization."""

    budget_inr: int = DEFAULT_FIXED_BUDGET_INR
    min_creators: int = DEFAULT_MIN_CREATORS
    max_mega_creators: int = DEFAULT_MAX_MEGA_CREATORS
    max_posts_per_creator: int = DEFAULT_MAX_POSTS_PER_CREATOR
    max_budget_share_per_creator: float = DEFAULT_MAX_BUDGET_SHARE_PER_CREATOR
    mega_creator_threshold: int = DEFAULT_MEGA_CREATOR_THRESHOLD
    objective: str = CampaignObjective.BALANCED.value
    risk_mode: str = RiskMode.EXPECTED.value
    diminishing_returns: bool = True
    diminishing_weights: tuple[float, ...] = (1.0, 0.90, 0.80)
    anomaly_penalty_weight: float = 0.85
    solver_time_limit_seconds: float = 10.0

    @property
    def max_spend_per_creator_inr(self) -> int:
        return int(self.budget_inr * self.max_budget_share_per_creator)

    @property
    def effective_slot_weights(self) -> tuple[float, ...]:
        if not self.diminishing_returns:
            return tuple(1.0 for _ in range(self.max_posts_per_creator))
        w = list(self.diminishing_weights)
        while len(w) < self.max_posts_per_creator:
            w.append(w[-1] if w else 1.0)
        return tuple(w[: self.max_posts_per_creator])


@dataclass(frozen=True)
class OptimizerCandidate:
    """Validated creator candidate entering the CP-SAT optimizer."""

    creator_id: str
    handle: str
    follower_count: int
    follower_tier: str
    unit_cost_inr: int
    is_mega: bool
    predicted_views: float
    predicted_views_low: float
    predicted_views_high: float
    predicted_engagement: float
    predicted_engagement_low: float
    predicted_engagement_high: float
    predicted_engagement_rate: float
    effective_trend_multiplier: float
    relevance_score: float
    anomaly_score: float
    risk_level: str


@dataclass(frozen=True)
class AllocationRecord:
    """Solver allocation decision for one selected creator."""

    creator_id: str
    handle: str
    follower_count: int
    follower_tier: str
    post_count: int
    unit_cost_inr: int
    total_cost_inr: int
    budget_share_pct: float
    predicted_views_total: float
    predicted_views_low_total: float
    predicted_views_high_total: float
    predicted_engagement_total: float
    predicted_engagement_low_total: float
    predicted_engagement_high_total: float
    utility_score: float
    rationale: str


@dataclass(frozen=True)
class ConstraintCheckResult:
    """Verification report entry for one hard constraint."""

    constraint: str
    limit_value: str
    actual_value: str
    satisfied: bool


@dataclass(frozen=True)
class OptimizerSolution:
    """Full output returned by the OR-Tools CP-SAT budget optimizer."""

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
    allocations: list[AllocationRecord] = field(default_factory=list)
    constraints_report: list[ConstraintCheckResult] = field(default_factory=list)
