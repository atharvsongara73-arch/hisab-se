"""Configuration dataclasses for the OR-Tools CP-SAT planner."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class PlanningLimits:
    """All planning constraints kept strictly configurable (never hardcoded inside solver)."""

    budget_inr: int = 1_000_000
    min_creators: int = 4
    max_mega_creators: int = 2
    max_posts_per_creator: int = 3
    max_budget_share_per_creator: float = 0.35
    mega_creator_threshold: int = 1_000_000
    min_recent_posts_28d: int = 3

    @property
    def max_spend_per_creator_inr(self) -> int:
        return int(self.budget_inr * self.max_budget_share_per_creator)


@dataclass(frozen=True)
class PlannerParams:
    """Objective weights and trust gate tuned strictly on development dates."""

    risk_lambda: float = 0.15       # Penalty on interval half-width in: adj_mid - lambda * half_width
    trend_beta: float = 0.10        # Multiplier bonus: 1 + beta * trend_growth_delta
    trust_threshold: float = 0.35   # Exclude creators with audit trust_score < trust_threshold
    brief_fit_threshold: float = 0.03
    avoid_terms: tuple[str, ...] = field(default_factory=tuple)
    excluded_creator_ids: tuple[str, ...] = field(default_factory=tuple)
