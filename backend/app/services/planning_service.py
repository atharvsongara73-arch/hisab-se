"""Orchestrated planning service: loads DB data, executes agents + optimizer, persists results."""

from __future__ import annotations

import uuid
from dataclasses import asdict
from datetime import UTC, datetime

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.base import CampaignContext
from app.core.constants import SYNTHETIC_DATA_DISCLAIMER, CampaignStatus, RunStatus
from app.core.exceptions import AppError, ValidationDomainError
from app.database.models import (
    AuditResult,
    Creator,
    HistoricalPost,
    OptimizationAllocation,
    OptimizationResult,
    PlanningRun,
    Prediction,
    TrendForecast,
)
from app.orchestrator.planner import CentralOrchestrator
from app.schemas.campaign import OptimizationSummary, PlanRequest, PlanResponse
from app.schemas.common import AgentStatusEntry
from app.services.campaign_service import get_campaign_or_404


def _load_dataframes(db: Session) -> tuple[pd.DataFrame, pd.DataFrame]:
    creators = db.scalars(select(Creator)).all()
    if not creators:
        raise ValidationDomainError(
            code="NO_CREATOR_DATA",
            message="No creators found in the database. Seed creator data before planning.",
        )

    creator_rows = [
        {
            "creator_id": str(c.id),
            "handle": c.handle,
            "display_name": c.display_name,
            "platform": c.platform,
            "primary_category": c.primary_category,
            "secondary_categories": list(c.secondary_categories or []),
            "language": c.language,
            "region": c.region,
            "follower_count": c.follower_count,
            "follower_tier": c.follower_tier,
            "cost_per_post_inr": c.cost_per_post_inr,
            "account_age_months": c.account_age_months,
            "is_synthetic": c.is_synthetic,
        }
        for c in creators
    ]

    posts = db.scalars(select(HistoricalPost)).all()
    post_rows = [
        {
            "creator_id": str(p.creator_id),
            "external_post_id": p.external_post_id,
            "published_at": p.published_at,
            "topic": p.topic,
            "content_type": p.content_type,
            "caption": p.caption,
            "hashtags": list(p.hashtags or []),
            "views": p.views,
            "likes": p.likes,
            "comments": p.comments,
            "shares": p.shares,
            "saves": p.saves,
            "engagement_rate": p.engagement_rate,
            "follower_count_at_post": p.follower_count_at_post,
            "is_sponsored": p.is_sponsored,
            "is_synthetic": p.is_synthetic,
        }
        for p in posts
    ]
    return pd.DataFrame(creator_rows), pd.DataFrame(post_rows)


def execute_campaign_plan(
    db: Session,
    campaign_id: uuid.UUID,
    plan_req: PlanRequest,
    orchestrator: CentralOrchestrator,
) -> PlanResponse:
    """Run all three agents + optimizer and atomically persist the full PlanningRun."""
    campaign = get_campaign_or_404(db, campaign_id)
    creators_df, posts_df = _load_dataframes(db)

    run = PlanningRun(
        campaign_id=campaign.id,
        status=RunStatus.RUNNING.value,
        risk_mode=plan_req.risk_mode.value,
        strict_audit_filter=plan_req.strict_audit_filter,
        started_at=datetime.now(UTC),
    )
    campaign.status = CampaignStatus.PLANNING.value
    db.add(run)
    db.commit()
    db.refresh(run)

    context = CampaignContext(
        campaign_id=str(campaign.id),
        name=campaign.name,
        brief=campaign.brief,
        target_topics=tuple(campaign.target_topics or []),
        target_categories=tuple(campaign.target_categories or []),
        keywords=tuple(campaign.keywords or []),
        objective=campaign.objective,
        budget_inr=campaign.budget_inr,
        start_date=campaign.start_date,
        duration_weeks=campaign.duration_weeks,
    )

    try:
        result = orchestrator.execute(
            context=context,
            creators_df=creators_df,
            posts_df=posts_df,
            risk_mode=plan_req.risk_mode.value,
            strict_audit_filter=plan_req.strict_audit_filter,
            min_relevance_score=plan_req.min_relevance_score,
            diminishing_returns=plan_req.diminishing_returns,
            allow_baseline_fallback=plan_req.allow_baseline_fallback,
        )
    except AppError as exc:
        run.status = RunStatus.FAILED.value
        run.warnings = [exc.message]
        run.completed_at = datetime.now(UTC)
        campaign.status = CampaignStatus.FAILED.value
        db.commit()
        raise
    except Exception as exc:
        run.status = RunStatus.FAILED.value
        run.warnings = [f"Unexpected orchestration error: {exc}"]
        run.completed_at = datetime.now(UTC)
        campaign.status = CampaignStatus.FAILED.value
        db.commit()
        raise

    # Persist all agent outputs and optimization results atomically
    for t in result.reconciled.trends:
        db.add(
            TrendForecast(
                run_id=run.id,
                campaign_id=campaign.id,
                topic=t.topic,
                trend_score=t.trend_score,
                brief_alignment_score=t.brief_alignment_score,
                growth_rate_pct=t.growth_rate_pct,
                momentum_label=t.momentum_label,
                weekly_forecast=[asdict(wk) for wk in t.weekly_forecast],
                historical_post_count=t.historical_post_count,
                confidence_score=t.confidence_score,
                is_synthetic=t.is_synthetic,
            )
        )

    for p in result.reconciled.predictions:
        db.add(
            Prediction(
                run_id=run.id,
                campaign_id=campaign.id,
                creator_id=uuid.UUID(p.creator_id),
                model_version=p.model_version,
                prediction_source=p.prediction_source,
                predicted_views=p.predicted_views,
                predicted_views_low=p.predicted_views_low,
                predicted_views_high=p.predicted_views_high,
                predicted_engagement=p.predicted_engagement,
                predicted_engagement_low=p.predicted_engagement_low,
                predicted_engagement_high=p.predicted_engagement_high,
                predicted_engagement_rate=p.predicted_engagement_rate,
                trend_multiplier=p.trend_multiplier,
                adjusted_expected_score=p.adjusted_expected_score,
                feature_snapshot=p.feature_snapshot,
                is_synthetic=p.is_synthetic,
            )
        )

    for a in result.reconciled.audits:
        db.add(
            AuditResult(
                run_id=run.id,
                campaign_id=campaign.id,
                creator_id=uuid.UUID(a.creator_id),
                anomaly_score=a.anomaly_score,
                risk_level=a.risk_level,
                anomaly_flags=a.anomaly_flags,
                relevance_score=a.relevance_score,
                relevance_label=a.relevance_label,
                matched_topics=a.matched_topics,
                eligible_for_optimization=a.eligible_for_optimization,
                exclusion_reason=a.exclusion_reason,
            )
        )

    sol = result.optimization
    opt_row = OptimizationResult(
        run_id=run.id,
        campaign_id=campaign.id,
        solver_name=sol.solver_name,
        solver_status=sol.solver_status,
        budget_inr=sol.budget_inr,
        total_spend_inr=sol.total_spend_inr,
        remaining_budget_inr=sol.remaining_budget_inr,
        budget_utilization_pct=sol.budget_utilization_pct,
        selected_creator_count=sol.selected_creator_count,
        mega_creator_count=sol.mega_creator_count,
        total_posts=sol.total_posts,
        total_predicted_views=sol.total_predicted_views,
        total_predicted_views_low=sol.total_predicted_views_low,
        total_predicted_views_high=sol.total_predicted_views_high,
        total_predicted_engagement=sol.total_predicted_engagement,
        total_predicted_engagement_low=sol.total_predicted_engagement_low,
        total_predicted_engagement_high=sol.total_predicted_engagement_high,
        objective_value=sol.objective_value,
        solve_time_ms=sol.solve_time_ms,
        constraints_report=[asdict(c) for c in sol.constraints_report],
        excluded_summary=result.reconciled.excluded_summary,
    )
    db.add(opt_row)
    db.flush()

    for alloc in sol.allocations:
        db.add(
            OptimizationAllocation(
                optimization_result_id=opt_row.id,
                creator_id=uuid.UUID(alloc.creator_id),
                post_count=alloc.post_count,
                unit_cost_inr=alloc.unit_cost_inr,
                total_cost_inr=alloc.total_cost_inr,
                budget_share_pct=alloc.budget_share_pct,
                predicted_views_total=alloc.predicted_views_total,
                predicted_engagement_total=alloc.predicted_engagement_total,
                utility_score=alloc.utility_score,
                rationale=alloc.rationale,
            )
        )

    run.status = result.status.value
    run.model_version = result.model_version
    run.agent_statuses = result.agent_statuses
    run.warnings = result.warnings
    run.conflict_resolutions = result.conflict_resolutions
    run.contains_synthetic_data = result.contains_synthetic_data
    run.total_duration_ms = result.total_duration_ms
    run.completed_at = datetime.now(UTC)

    campaign.latest_run_id = run.id
    campaign.status = (
        CampaignStatus.DEGRADED.value
        if result.status == RunStatus.DEGRADED
        else CampaignStatus.PLANNED.value
    )
    db.commit()

    disclaimer = (
        SYNTHETIC_DATA_DISCLAIMER
        if result.contains_synthetic_data
        else "Results computed from imported historical dataset records."
    )

    return PlanResponse(
        run_id=run.id,
        campaign_id=campaign.id,
        status=run.status,
        model_version=result.model_version,
        contains_synthetic_data=result.contains_synthetic_data,
        disclaimer=disclaimer,
        agent_statuses={k: AgentStatusEntry(**v) for k, v in result.agent_statuses.items()},
        warnings=result.warnings,
        conflict_resolutions_count=len(result.conflict_resolutions),
        optimization_summary=OptimizationSummary(
            solver_name=sol.solver_name,
            solver_status=sol.solver_status,
            budget_inr=sol.budget_inr,
            total_spend_inr=sol.total_spend_inr,
            remaining_budget_inr=sol.remaining_budget_inr,
            budget_utilization_pct=sol.budget_utilization_pct,
            selected_creator_count=sol.selected_creator_count,
            mega_creator_count=sol.mega_creator_count,
            total_posts=sol.total_posts,
            total_predicted_views=sol.total_predicted_views,
            total_predicted_views_low=sol.total_predicted_views_low,
            total_predicted_views_high=sol.total_predicted_views_high,
            total_predicted_engagement=sol.total_predicted_engagement,
            total_predicted_engagement_low=sol.total_predicted_engagement_low,
            total_predicted_engagement_high=sol.total_predicted_engagement_high,
            solve_time_ms=sol.solve_time_ms,
        ),
        results_url=f"/api/campaigns/{campaign.id}/results?run_id={run.id}",
    )
