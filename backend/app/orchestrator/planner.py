"""Central Orchestrator executing Trend Scout, Influencer Intel, Campaign Auditor, and Optimizer."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import pandas as pd

from app.agents.base import CampaignContext
from app.agents.campaign_auditor import CampaignAuditorAgent
from app.agents.influencer_intel import InfluencerIntelAgent
from app.agents.trend_scout import TrendScoutAgent
from app.core.config import Settings
from app.core.constants import AgentStatus, RunStatus
from app.core.logging import get_logger
from app.optimizer.budget_optimizer import BudgetOptimizer
from app.optimizer.models import OptimizerConfig, OptimizerSolution
from app.orchestrator.validator import ReconciledPlanInputs, validate_and_reconcile

logger = get_logger(__name__)


@dataclass
class OrchestratorResult:
    """Complete output of one orchestrated planning execution."""

    status: RunStatus
    model_version: str
    agent_statuses: dict[str, dict]
    warnings: list[str]
    conflict_resolutions: list[dict]
    reconciled: ReconciledPlanInputs
    optimization: OptimizerSolution
    total_duration_ms: int
    contains_synthetic_data: bool


class CentralOrchestrator:
    """Coordinates the three specialized agents, validates results, and invokes OR-Tools."""

    def __init__(
        self,
        settings: Settings,
        *,
        trend_scout: TrendScoutAgent | None = None,
        influencer_intel: InfluencerIntelAgent | None = None,
        campaign_auditor: CampaignAuditorAgent | None = None,
        optimizer: BudgetOptimizer | None = None,
    ) -> None:
        self.settings = settings
        self.trend_scout = trend_scout or TrendScoutAgent(
            horizon_weeks=settings.trend_forecast_weeks,
            min_history_weeks=settings.min_trend_history_weeks,
            multiplier_min=settings.trend_multiplier_min,
            multiplier_max=settings.trend_multiplier_max,
        )
        self.influencer_intel = influencer_intel or InfluencerIntelAgent(
            model_dir=settings.model_dir,
            configured_version=settings.active_model_version,
        )
        self.campaign_auditor = campaign_auditor or CampaignAuditorAgent(
            medium_threshold=settings.anomaly_medium_threshold,
            high_threshold=settings.anomaly_high_threshold,
        )
        self.optimizer = optimizer or BudgetOptimizer()

    def execute(
        self,
        *,
        context: CampaignContext,
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        risk_mode: str = "expected",
        strict_audit_filter: bool = True,
        min_relevance_score: float = 0.15,
        diminishing_returns: bool = True,
        allow_baseline_fallback: bool = False,
    ) -> OrchestratorResult:
        start_total = time.perf_counter()

        # Step 1: Trend Scout analyzes historical topics and forecasts 4 weeks ahead
        trend_env = self.trend_scout.run(posts_df, context)
        topic_mult_map = (
            trend_env.payload.topic_multiplier_map
            if trend_env.payload is not None
            else {}
        )

        # Step 2: Run Influencer Intel & Campaign Auditor independently in parallel
        with ThreadPoolExecutor(max_workers=2) as pool:
            intel_future = pool.submit(
                self.influencer_intel.run,
                creators_df,
                posts_df,
                context,
                topic_multiplier_map=topic_mult_map,
                allow_baseline_fallback=allow_baseline_fallback,
            )
            audit_future = pool.submit(
                self.campaign_auditor.run,
                creators_df,
                posts_df,
                context,
            )
            intel_env = intel_future.result()
            auditor_env = audit_future.result()

        # Step 3: Validate envelopes, handle missing outputs, and reconcile conflicts
        reconciled = validate_and_reconcile(
            creators_df=creators_df,
            trend_env=trend_env,
            intel_env=intel_env,
            auditor_env=auditor_env,
            strict_audit_filter=strict_audit_filter,
            min_relevance_score=min_relevance_score,
            mega_creator_threshold=self.settings.mega_creator_threshold,
        )

        # Step 4: Solve constrained budget optimization via Google OR-Tools CP-SAT
        opt_config = OptimizerConfig(
            budget_inr=context.budget_inr,
            min_creators=self.settings.min_creators,
            max_mega_creators=self.settings.max_mega_creators,
            max_posts_per_creator=self.settings.max_posts_per_creator,
            max_budget_share_per_creator=self.settings.max_budget_share_per_creator,
            mega_creator_threshold=self.settings.mega_creator_threshold,
            objective=context.objective,
            risk_mode=risk_mode,
            diminishing_returns=diminishing_returns,
            diminishing_weights=self.settings.diminishing_weights_tuple,
            anomaly_penalty_weight=self.settings.anomaly_penalty_weight,
            solver_time_limit_seconds=self.settings.solver_time_limit_seconds,
        )
        solution = self.optimizer.optimize(reconciled.candidates, opt_config)

        total_ms = max(0, int(round((time.perf_counter() - start_total) * 1000.0)))
        agent_statuses = {
            "trend_scout": {
                "status": trend_env.status.value,
                "latency_ms": trend_env.latency_ms,
                "warnings": trend_env.warnings,
            },
            "influencer_intel": {
                "status": intel_env.status.value,
                "latency_ms": intel_env.latency_ms,
                "warnings": intel_env.warnings,
            },
            "campaign_auditor": {
                "status": auditor_env.status.value,
                "latency_ms": auditor_env.latency_ms,
                "warnings": auditor_env.warnings,
            },
            "optimizer": {
                "status": AgentStatus.OK.value,
                "latency_ms": solution.solve_time_ms,
                "warnings": [],
            },
        }

        contains_synthetic = bool(
            creators_df.get("is_synthetic", pd.Series([False])).any()
            or posts_df.get("is_synthetic", pd.Series([False])).any()
        )
        final_status = RunStatus.DEGRADED if reconciled.degraded else RunStatus.COMPLETED

        logger.info(
            "Orchestration finished for campaign=%s status=%s spend=%s creators=%s duration_ms=%s",
            context.campaign_id,
            final_status.value,
            solution.total_spend_inr,
            solution.selected_creator_count,
            total_ms,
        )

        return OrchestratorResult(
            status=final_status,
            model_version=reconciled.model_version,
            agent_statuses=agent_statuses,
            warnings=reconciled.warnings,
            conflict_resolutions=reconciled.conflict_resolutions,
            reconciled=reconciled,
            optimization=solution,
            total_duration_ms=total_ms,
            contains_synthetic_data=contains_synthetic,
        )
