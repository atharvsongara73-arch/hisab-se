"""Unit tests for OR-Tools CP-SAT budget optimizer constraints and infeasibility."""

import pytest

from app.core.exceptions import OptimizationInfeasibleError
from app.core.pricing import get_cost_per_post_inr, get_follower_tier
from app.optimizer.budget_optimizer import BudgetOptimizer
from app.optimizer.models import OptimizerCandidate, OptimizerConfig


def _candidate(
    idx: int,
    followers: int,
    views: float = 50_000,
    eng: float = 2_500,
    rel: float = 0.8,
    anom: float = 0.1,
) -> OptimizerCandidate:
    return OptimizerCandidate(
        creator_id=f"c-{idx}",
        handle=f"@creator_{idx}",
        follower_count=followers,
        follower_tier=get_follower_tier(followers).value,
        unit_cost_inr=get_cost_per_post_inr(followers),
        is_mega=followers >= 1_000_000,
        predicted_views=views,
        predicted_views_low=views * 0.75,
        predicted_views_high=views * 1.25,
        predicted_engagement=eng,
        predicted_engagement_low=eng * 0.75,
        predicted_engagement_high=eng * 1.25,
        predicted_engagement_rate=eng / max(views, 1.0),
        effective_trend_multiplier=1.1,
        relevance_score=rel,
        anomaly_score=anom,
        risk_level="low" if anom < 0.45 else "high",
    )


@pytest.mark.unit
def test_optimizer_enforces_all_hard_constraints():
    # Include 6 enticing mega-creators + macro/mid/micro/nano creators
    candidates = [
        _candidate(i, 2_000_000, views=900_000, eng=45_000) for i in range(6)
    ] + [
        _candidate(10 + i, 500_000, views=320_000, eng=14_000) for i in range(5)
    ] + [
        _candidate(20 + i, 120_000, views=110_000, eng=6_000) for i in range(8)
    ] + [
        _candidate(30 + i, 25_000, views=28_000, eng=2_100) for i in range(8)
    ] + [
        _candidate(40 + i, 6_000, views=9_000, eng=850) for i in range(8)
    ]

    config = OptimizerConfig(budget_inr=1_000_000, diminishing_returns=True)
    sol = BudgetOptimizer().optimize(candidates, config)

    assert sol.solver_status in ("OPTIMAL", "FEASIBLE")
    assert sol.total_spend_inr <= 1_000_000
    assert sol.remaining_budget_inr == 1_000_000 - sol.total_spend_inr
    assert sol.selected_creator_count >= 4
    assert sol.mega_creator_count <= 2
    assert all(c.satisfied for c in sol.constraints_report)

    for alloc in sol.allocations:
        assert 1 <= alloc.post_count <= 3
        assert alloc.total_cost_inr == alloc.post_count * alloc.unit_cost_inr
        assert alloc.total_cost_inr <= 350_000
        # Mathematical consequence of ₹3,00,000/post & ₹3,50,000 cap
        if alloc.follower_count >= 1_000_000:
            assert alloc.post_count == 1
        # Mathematical consequence of ₹1,20,000/post & ₹3,50,000 cap
        if 250_000 <= alloc.follower_count < 1_000_000:
            assert alloc.post_count <= 2


@pytest.mark.unit
def test_optimizer_infeasible_with_fewer_than_4_creators():
    candidates = [_candidate(i, 100_000) for i in range(3)]
    with pytest.raises(OptimizationInfeasibleError, match="at least 4"):
        BudgetOptimizer().optimize(candidates, OptimizerConfig())


@pytest.mark.unit
def test_optimizer_infeasible_when_only_mega_creators_cannot_reach_min_4():
    # Only 4 mega creators, but max 2 mega creators allowed -> impossible to reach min 4!
    candidates = [_candidate(i, 1_500_000) for i in range(4)]
    with pytest.raises(OptimizationInfeasibleError):
        BudgetOptimizer().optimize(candidates, OptimizerConfig())
