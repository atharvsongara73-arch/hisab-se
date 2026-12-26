"""Google OR-Tools CP-SAT budget optimizer for HISAB SE."""

from __future__ import annotations

import time

from ortools.sat.python import cp_model

from app.core.exceptions import OptimizationInfeasibleError
from app.optimizer.models import (
    AllocationRecord,
    OptimizerCandidate,
    OptimizerConfig,
    OptimizerSolution,
)
from app.optimizer.scoring import compute_candidate_utilities
from app.optimizer.verifier import verify_solution_constraints

INT_SCALE = 1000


def _build_rationale(c: OptimizerCandidate, post_count: int, config: OptimizerConfig) -> str:
    parts = [
        f"{post_count} post(s) at INR {c.unit_cost_inr:,}/post ({c.follower_tier} tier)",
        f"relevance {c.relevance_score:.2f}",
        f"trend x{c.effective_trend_multiplier:.2f}",
        f"risk {c.risk_level} ({c.anomaly_score:.2f})",
    ]
    if config.diminishing_returns and post_count > 1:
        parts.append("diminishing-return weighted")
    return "; ".join(parts)


class BudgetOptimizer:
    """Exact integer constraint optimizer using Google OR-Tools CP-SAT."""

    solver_name = "ortools_cp_sat"

    def optimize(
        self,
        candidates: list[OptimizerCandidate],
        config: OptimizerConfig,
    ) -> OptimizerSolution:
        """Select optimal creator-post allocations respecting all challenge constraints."""
        start = time.perf_counter()

        # Pre-flight feasibility checks with explicit diagnostic messages
        if len(candidates) < config.min_creators:
            raise OptimizationInfeasibleError(
                f"Only {len(candidates)} eligible creators available, but at least "
                f"{config.min_creators} are required.",
                details={
                    "eligible_creators": len(candidates),
                    "required_min_creators": config.min_creators,
                },
            )

        max_per_creator = config.max_spend_per_creator_inr
        # Filter out any candidate whose single post exceeds the 35% per-creator cap
        affordable = [c for c in candidates if c.unit_cost_inr <= max_per_creator]
        if len(affordable) < config.min_creators:
            raise OptimizationInfeasibleError(
                f"Only {len(affordable)} eligible creators have a single-post cost within the "
                f"per-creator cap of INR {max_per_creator:,}.",
                details={
                    "affordable_creators": len(affordable),
                    "max_spend_per_creator_inr": max_per_creator,
                },
            )

        # Quick lower-bound check for minimum spend of choosing min_creators respecting mega cap
        non_mega_costs = sorted(c.unit_cost_inr for c in affordable if not c.is_mega)
        mega_costs = sorted(c.unit_cost_inr for c in affordable if c.is_mega)
        min_possible_costs = sorted(non_mega_costs + mega_costs[: config.max_mega_creators])[
            : config.min_creators
        ]
        if len(min_possible_costs) < config.min_creators or sum(min_possible_costs) > config.budget_inr:
            raise OptimizationInfeasibleError(
                "No combination of eligible creators can meet the minimum creator count within "
                f"budget INR {config.budget_inr:,} and mega-creator cap ({config.max_mega_creators}).",
                details={
                    "min_feasible_spend_inr": sum(min_possible_costs) if min_possible_costs else None,
                    "budget_inr": config.budget_inr,
                },
            )

        utilities = compute_candidate_utilities(affordable, config)
        max_util = max(utilities.values(), default=1.0)
        # Keep objective coefficients safely bounded well below int64 max
        scale = INT_SCALE if max_util <= 10_000 else 10_000_000.0 / max_util
        slot_weights = config.effective_slot_weights
        k_max = config.max_posts_per_creator

        model = cp_model.CpModel()
        y_vars: dict[tuple[int, int], cp_model.IntVar] = {}
        x_vars: list[cp_model.IntVar] = []
        p_vars: list[cp_model.IntVar] = []

        total_cost_terms = []
        mega_select_terms = []
        objective_terms = []

        for i, c in enumerate(affordable):
            slots = [model.new_bool_var(f"y_{i}_{k}") for k in range(k_max)]
            for k in range(k_max):
                y_vars[(i, k)] = slots[k]
                if k > 0:
                    # Symmetry breaking: slot k can only be active if slot k-1 is active
                    model.add(slots[k] <= slots[k - 1])

            x_i = slots[0]  # Selected iff at least 1 post assigned
            p_i = model.new_int_var(0, k_max, f"p_{i}")
            model.add(p_i == sum(slots))

            # Hard constraint: max 35% of budget per creator
            model.add(c.unit_cost_inr * p_i <= max_per_creator)

            x_vars.append(x_i)
            p_vars.append(p_i)
            total_cost_terms.append(c.unit_cost_inr * p_i)
            if c.is_mega:
                mega_select_terms.append(x_i)

            base_u = utilities[c.creator_id]
            for k in range(k_max):
                coeff = max(1, int(round(base_u * slot_weights[k] * scale)))
                objective_terms.append(coeff * slots[k])

        # Hard constraint: total spend <= fixed budget
        model.add(sum(total_cost_terms) <= config.budget_inr)
        # Hard constraint: at least min_creators selected
        model.add(sum(x_vars) >= config.min_creators)
        # Hard constraint: at most max_mega_creators with 1M+ followers
        if mega_select_terms:
            model.add(sum(mega_select_terms) <= config.max_mega_creators)

        model.maximize(sum(objective_terms))

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = config.solver_time_limit_seconds
        solver.parameters.num_search_workers = 1  # Deterministic reproducible solutions
        status_code = solver.solve(model)
        status_name = solver.status_name(status_code)
        solve_time_ms = max(0, int(round((time.perf_counter() - start) * 1000.0)))

        if status_code not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            raise OptimizationInfeasibleError(
                f"OR-Tools CP-SAT returned status '{status_name}' for the current constraints.",
                details={
                    "solver_status": status_name,
                    "eligible_creators": len(affordable),
                    "budget_inr": config.budget_inr,
                },
            )

        allocations: list[AllocationRecord] = []
        for i, c in enumerate(affordable):
            post_count = int(solver.value(p_vars[i]))
            if post_count <= 0:
                continue
            total_cost = post_count * c.unit_cost_inr
            share_pct = round((total_cost / config.budget_inr) * 100.0, 2)
            # Apply slot weight only to utility score; report raw expected views/eng totals transparently
            effective_mult = sum(slot_weights[:post_count])
            u_total = round(utilities[c.creator_id] * effective_mult, 2)

            allocations.append(
                AllocationRecord(
                    creator_id=c.creator_id,
                    handle=c.handle,
                    follower_count=c.follower_count,
                    follower_tier=c.follower_tier,
                    post_count=post_count,
                    unit_cost_inr=c.unit_cost_inr,
                    total_cost_inr=total_cost,
                    budget_share_pct=share_pct,
                    predicted_views_total=round(c.predicted_views * post_count, 2),
                    predicted_views_low_total=round(c.predicted_views_low * post_count, 2),
                    predicted_views_high_total=round(c.predicted_views_high * post_count, 2),
                    predicted_engagement_total=round(c.predicted_engagement * post_count, 2),
                    predicted_engagement_low_total=round(c.predicted_engagement_low * post_count, 2),
                    predicted_engagement_high_total=round(c.predicted_engagement_high * post_count, 2),
                    utility_score=u_total,
                    rationale=_build_rationale(c, post_count, config),
                )
            )

        allocations.sort(key=lambda a: (a.total_cost_inr, a.utility_score), reverse=True)

        # Independent post-solve hard constraint audit
        all_ok, checks = verify_solution_constraints(allocations, config)
        if not all_ok:
            failed = [c.constraint for c in checks if not c.satisfied]
            raise OptimizationInfeasibleError(
                f"Post-solve verification failed on constraints: {failed}",
                details={"failed_constraints": failed},
            )

        total_spend = sum(a.total_cost_inr for a in allocations)
        remaining = config.budget_inr - total_spend
        mega_count = sum(1 for a in allocations if a.follower_count >= config.mega_creator_threshold)

        return OptimizerSolution(
            solver_name=self.solver_name,
            solver_status=status_name,
            budget_inr=config.budget_inr,
            total_spend_inr=total_spend,
            remaining_budget_inr=remaining,
            budget_utilization_pct=round((total_spend / config.budget_inr) * 100.0, 2),
            selected_creator_count=len(allocations),
            mega_creator_count=mega_count,
            total_posts=sum(a.post_count for a in allocations),
            total_predicted_views=round(sum(a.predicted_views_total for a in allocations), 2),
            total_predicted_views_low=round(sum(a.predicted_views_low_total for a in allocations), 2),
            total_predicted_views_high=round(sum(a.predicted_views_high_total for a in allocations), 2),
            total_predicted_engagement=round(sum(a.predicted_engagement_total for a in allocations), 2),
            total_predicted_engagement_low=round(
                sum(a.predicted_engagement_low_total for a in allocations), 2
            ),
            total_predicted_engagement_high=round(
                sum(a.predicted_engagement_high_total for a in allocations), 2
            ),
            objective_value=round(float(solver.objective_value) / scale, 2),
            solve_time_ms=solve_time_ms,
            allocations=allocations,
            constraints_report=checks,
        )
