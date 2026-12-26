"""Validation, missing-output handling, and conflict resolution for agent outputs."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from app.agents.base import AgentEnvelope
from app.agents.campaign_auditor import CampaignAuditorOutput, CreatorAuditItem
from app.agents.influencer_intel import CreatorPredictionItem, InfluencerIntelOutput
from app.agents.trend_scout import TopicTrendItem, TrendScoutOutput
from app.core.constants import AgentStatus, RelevanceLabel, RiskLevel
from app.core.exceptions import ModelUnavailableError
from app.core.pricing import get_cost_per_post_inr, get_follower_tier, is_mega_creator
from app.optimizer.models import OptimizerCandidate


@dataclass
class ValidatedAuditRow:
    """Merged audit + eligibility verdict persisted to audit_results."""

    creator_id: str
    anomaly_score: float
    risk_level: str
    anomaly_flags: list[str]
    relevance_score: float
    relevance_label: str
    matched_topics: list[str]
    eligible_for_optimization: bool
    exclusion_reason: str | None


@dataclass
class ValidatedPredictionRow:
    """Validated creator prediction with effective trend multiplier."""

    creator_id: str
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
    feature_snapshot: dict
    is_synthetic: bool


@dataclass
class ReconciledPlanInputs:
    """Validated, conflict-resolved payload ready for the optimizer and persistence."""

    trends: list[TopicTrendItem]
    predictions: list[ValidatedPredictionRow]
    audits: list[ValidatedAuditRow]
    candidates: list[OptimizerCandidate]
    model_version: str
    degraded: bool
    warnings: list[str] = field(default_factory=list)
    conflict_resolutions: list[dict] = field(default_factory=list)
    excluded_summary: dict[str, int] = field(default_factory=dict)


def _is_valid_prediction(pred: CreatorPredictionItem) -> bool:
    vals = (
        pred.predicted_views,
        pred.predicted_views_low,
        pred.predicted_views_high,
        pred.predicted_engagement,
        pred.predicted_engagement_low,
        pred.predicted_engagement_high,
    )
    if any(not math.isfinite(v) or v < 0.0 for v in vals):
        return False
    if not (pred.predicted_views_low <= pred.predicted_views <= pred.predicted_views_high):
        return False
    if not (
        pred.predicted_engagement_low
        <= pred.predicted_engagement
        <= pred.predicted_engagement_high
    ):
        return False
    return True


def validate_and_reconcile(
    *,
    creators_df: pd.DataFrame,
    trend_env: AgentEnvelope[TrendScoutOutput],
    intel_env: AgentEnvelope[InfluencerIntelOutput],
    auditor_env: AgentEnvelope[CampaignAuditorOutput],
    strict_audit_filter: bool = True,
    min_relevance_score: float = 0.15,
    mega_creator_threshold: int = 1_000_000,
) -> ReconciledPlanInputs:
    """Validate all agent envelopes, fill missing optional outputs, and resolve conflicts."""
    warnings: list[str] = []
    conflicts: list[dict] = []
    degraded = False

    # 1. Trend Scout (optional: neutral fallback if missing/failed)
    trends: list[TopicTrendItem] = []
    if trend_env.status == AgentStatus.FAILED or trend_env.payload is None:
        degraded = True
        warnings.append(
            "TrendScoutAgent unavailable; proceeding with neutral trend multiplier (1.0)."
        )
        warnings.extend(trend_env.errors)
    else:
        trends = list(trend_env.payload.topics)
        if trend_env.status == AgentStatus.DEGRADED:
            degraded = True
        warnings.extend(trend_env.warnings)

    # 2. Influencer Intel (critical: never silently fabricate predictions)
    if intel_env.status == AgentStatus.FAILED or intel_env.payload is None:
        err_msg = "; ".join(intel_env.errors) or "InfluencerIntelAgent returned no predictions."
        raise ModelUnavailableError(err_msg)
    if intel_env.status == AgentStatus.DEGRADED:
        degraded = True
    warnings.extend(intel_env.warnings)

    pred_by_creator: dict[str, CreatorPredictionItem] = {
        p.creator_id: p for p in intel_env.payload.predictions
    }
    model_version = intel_env.payload.model_version

    # 3. Campaign Auditor (degradable: conservative unknown defaults if missing/failed)
    auditor_missing = auditor_env.status == AgentStatus.FAILED or auditor_env.payload is None
    audit_by_creator: dict[str, CreatorAuditItem] = {}
    if auditor_missing:
        degraded = True
        warnings.append(
            "CampaignAuditorAgent unavailable; assigning conservative unknown risk (0.50) "
            "and neutral relevance (0.35)."
        )
        warnings.extend(auditor_env.errors)
    else:
        audit_by_creator = {a.creator_id: a for a in auditor_env.payload.audits}
        if auditor_env.status == AgentStatus.DEGRADED:
            degraded = True
        warnings.extend(auditor_env.warnings)

    # Compute 75th percentile predicted views to detect high-reach vs high-risk conflicts
    valid_views = [p.predicted_views for p in pred_by_creator.values() if _is_valid_prediction(p)]
    high_views_cutoff = float(np.quantile(valid_views, 0.75)) if valid_views else float("inf")

    validated_preds: list[ValidatedPredictionRow] = []
    validated_audits: list[ValidatedAuditRow] = []
    candidates: list[OptimizerCandidate] = []

    excluded_summary = {
        "excluded_missing_prediction": 0,
        "excluded_invalid_prediction": 0,
        "excluded_high_anomaly": 0,
        "excluded_low_relevance": 0,
    }

    for c in creators_df.to_dict(orient="records"):
        cid = str(c["creator_id"])
        handle = str(c["handle"])
        followers = int(c["follower_count"])
        tier = get_follower_tier(followers).value
        unit_cost = get_cost_per_post_inr(followers)
        is_mega = is_mega_creator(followers, mega_creator_threshold)

        pred = pred_by_creator.get(cid)
        if pred is None:
            excluded_summary["excluded_missing_prediction"] += 1
            warnings.append(f"Creator {handle} missing prediction; excluded from optimization.")
            continue

        if not _is_valid_prediction(pred):
            excluded_summary["excluded_invalid_prediction"] += 1
            warnings.append(f"Creator {handle} returned invalid/NaN prediction bounds; excluded.")
            continue

        raw_audit = audit_by_creator.get(cid)
        if raw_audit is None:
            a_score = 0.50
            risk_level = RiskLevel.UNKNOWN.value
            a_flags = ["auditor_missing_default"]
            rel_score = 0.35
            rel_label = RelevanceLabel.MEDIUM.value
            matched_topics: list[str] = []
        else:
            a_score = float(np.clip(raw_audit.anomaly_score, 0.0, 1.0))
            risk_level = raw_audit.risk_level
            a_flags = list(raw_audit.anomaly_flags)
            rel_score = float(np.clip(raw_audit.relevance_score, 0.0, 1.0))
            rel_label = raw_audit.relevance_label
            matched_topics = list(raw_audit.matched_topics)

        raw_mult = float(pred.trend_multiplier) if trends else 1.0
        effective_mult = raw_mult
        # Conflict resolution: damp trend boost when creator content is irrelevant to brief
        if raw_mult > 1.05 and rel_score < 0.25:
            effective_mult = round(1.0 + rel_score * (raw_mult - 1.0), 4)
            conflicts.append(
                {
                    "type": "trend_vs_irrelevance",
                    "creator_id": cid,
                    "handle": handle,
                    "action": f"Gated trend multiplier from {raw_mult:.2f} to {effective_mult:.2f}",
                    "details": f"relevance_score={rel_score:.2f} < 0.25",
                }
            )

        eligible = True
        exclusion_reason: str | None = None

        # Conflict resolution: high predicted views vs high anomaly risk
        if risk_level == RiskLevel.HIGH.value:
            if pred.predicted_views >= high_views_cutoff:
                conflicts.append(
                    {
                        "type": "high_views_vs_high_anomaly",
                        "creator_id": cid,
                        "handle": handle,
                        "action": "excluded" if strict_audit_filter else "heavily_penalized",
                        "details": (
                            f"predicted_views={pred.predicted_views:.0f}, "
                            f"anomaly_score={a_score:.2f}, flags={a_flags}"
                        ),
                    }
                )
            if strict_audit_filter:
                eligible = False
                exclusion_reason = f"High anomaly risk ({a_score:.2f}): {', '.join(a_flags) or 'flagged'}"
                excluded_summary["excluded_high_anomaly"] += 1

        if eligible and rel_score < min_relevance_score:
            eligible = False
            exclusion_reason = (
                f"Low brief relevance ({rel_score:.2f} < threshold {min_relevance_score:.2f})"
            )
            excluded_summary["excluded_low_relevance"] += 1

        adj_score = round(
            float(
                pred.predicted_engagement
                * effective_mult
                * (0.25 + 0.75 * rel_score)
                * max(0.05, 1.0 - 0.85 * a_score)
            ),
            2,
        )

        validated_preds.append(
            ValidatedPredictionRow(
                creator_id=cid,
                model_version=pred.model_version,
                prediction_source=pred.prediction_source,
                predicted_views=pred.predicted_views,
                predicted_views_low=pred.predicted_views_low,
                predicted_views_high=pred.predicted_views_high,
                predicted_engagement=pred.predicted_engagement,
                predicted_engagement_low=pred.predicted_engagement_low,
                predicted_engagement_high=pred.predicted_engagement_high,
                predicted_engagement_rate=pred.predicted_engagement_rate,
                trend_multiplier=effective_mult,
                adjusted_expected_score=adj_score,
                feature_snapshot=pred.feature_snapshot,
                is_synthetic=pred.is_synthetic,
            )
        )
        validated_audits.append(
            ValidatedAuditRow(
                creator_id=cid,
                anomaly_score=round(a_score, 4),
                risk_level=risk_level,
                anomaly_flags=a_flags,
                relevance_score=round(rel_score, 4),
                relevance_label=rel_label,
                matched_topics=matched_topics,
                eligible_for_optimization=eligible,
                exclusion_reason=exclusion_reason,
            )
        )

        if eligible:
            candidates.append(
                OptimizerCandidate(
                    creator_id=cid,
                    handle=handle,
                    follower_count=followers,
                    follower_tier=tier,
                    unit_cost_inr=unit_cost,
                    is_mega=is_mega,
                    predicted_views=pred.predicted_views,
                    predicted_views_low=pred.predicted_views_low,
                    predicted_views_high=pred.predicted_views_high,
                    predicted_engagement=pred.predicted_engagement,
                    predicted_engagement_low=pred.predicted_engagement_low,
                    predicted_engagement_high=pred.predicted_engagement_high,
                    predicted_engagement_rate=pred.predicted_engagement_rate,
                    effective_trend_multiplier=effective_mult,
                    relevance_score=rel_score,
                    anomaly_score=a_score,
                    risk_level=risk_level,
                )
            )

    return ReconciledPlanInputs(
        trends=trends,
        predictions=validated_preds,
        audits=validated_audits,
        candidates=candidates,
        model_version=model_version,
        degraded=degraded,
        warnings=warnings,
        conflict_resolutions=conflicts,
        excluded_summary=excluded_summary,
    )
