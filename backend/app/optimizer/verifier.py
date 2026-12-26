"""Independent post-solve verifier asserting every hard HISAB SE constraint."""

from __future__ import annotations

from app.core.pricing import get_cost_per_post_inr, is_mega_creator
from app.optimizer.models import (
    AllocationRecord,
    ConstraintCheckResult,
    OptimizerConfig,
)


def verify_solution_constraints(
    allocations: list[AllocationRecord],
    config: OptimizerConfig,
) -> tuple[bool, list[ConstraintCheckResult]]:
    """Independently check all budget, tier, post-count, share, and rate-card rules."""
    total_spend = sum(a.total_cost_inr for a in allocations)
    creator_count = len(allocations)
    mega_count = sum(
        1 for a in allocations if is_mega_creator(a.follower_count, config.mega_creator_threshold)
    )
    max_posts_used = max((a.post_count for a in allocations), default=0)
    max_spend_used = max((a.total_cost_inr for a in allocations), default=0)
    max_allowed_per_creator = config.max_spend_per_creator_inr

    rate_card_ok = all(
        a.unit_cost_inr == get_cost_per_post_inr(a.follower_count)
        and a.total_cost_inr == a.post_count * a.unit_cost_inr
        for a in allocations
    )
    unique_creators_ok = len({a.creator_id for a in allocations}) == creator_count

    checks = [
        ConstraintCheckResult(
            constraint="total_budget_cap",
            limit_value=f"<= INR {config.budget_inr:,}",
            actual_value=f"INR {total_spend:,}",
            satisfied=total_spend <= config.budget_inr,
        ),
        ConstraintCheckResult(
            constraint="min_creators",
            limit_value=f">= {config.min_creators}",
            actual_value=str(creator_count),
            satisfied=creator_count >= config.min_creators,
        ),
        ConstraintCheckResult(
            constraint="max_mega_creators_1m_plus",
            limit_value=f"<= {config.max_mega_creators}",
            actual_value=str(mega_count),
            satisfied=mega_count <= config.max_mega_creators,
        ),
        ConstraintCheckResult(
            constraint="max_posts_per_creator",
            limit_value=f"<= {config.max_posts_per_creator}",
            actual_value=str(max_posts_used),
            satisfied=all(1 <= a.post_count <= config.max_posts_per_creator for a in allocations),
        ),
        ConstraintCheckResult(
            constraint="max_budget_share_per_creator",
            limit_value=f"<= {config.max_budget_share_per_creator * 100:.0f}% (INR {max_allowed_per_creator:,})",
            actual_value=f"INR {max_spend_used:,} ({(max_spend_used / config.budget_inr) * 100:.2f}%)",
            satisfied=max_spend_used <= max_allowed_per_creator,
        ),
        ConstraintCheckResult(
            constraint="rate_card_integrity",
            limit_value="exact tier pricing * post_count",
            actual_value="verified" if (rate_card_ok and unique_creators_ok) else "mismatch",
            satisfied=rate_card_ok and unique_creators_ok,
        ),
    ]
    return all(c.satisfied for c in checks), checks
