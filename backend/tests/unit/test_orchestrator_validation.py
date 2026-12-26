"""Unit tests for orchestrator output validation, missing agents, and conflict resolution."""

import pandas as pd
import pytest

from app.agents.base import AgentEnvelope
from app.agents.campaign_auditor import CampaignAuditorOutput, CreatorAuditItem
from app.agents.influencer_intel import CreatorPredictionItem, InfluencerIntelOutput
from app.agents.trend_scout import TrendScoutOutput
from app.core.constants import AgentStatus
from app.core.exceptions import ModelUnavailableError
from app.orchestrator.validator import validate_and_reconcile


def _make_creators_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"creator_id": "c1", "handle": "@high_risk_viral", "follower_count": 150_000},
            {"creator_id": "c2", "handle": "@irrelevant_trend", "follower_count": 120_000},
            {"creator_id": "c3", "handle": "@nan_pred", "follower_count": 80_000},
            {"creator_id": "c4", "handle": "@good_creator", "follower_count": 90_000},
        ]
    )


def _make_pred(cid: str, views: float, mult: float = 1.2) -> CreatorPredictionItem:
    return CreatorPredictionItem(
        creator_id=cid,
        model_version="xgb-v1",
        prediction_source="xgboost_ml",
        predicted_views=views,
        predicted_views_low=views * 0.8,
        predicted_views_high=views * 1.2,
        predicted_engagement=views * 0.04,
        predicted_engagement_low=views * 0.03,
        predicted_engagement_high=views * 0.05,
        predicted_engagement_rate=0.04,
        trend_multiplier=mult,
        feature_snapshot={},
        is_synthetic=True,
    )


@pytest.mark.unit
def test_missing_trend_and_auditor_degrade_safely():
    c_df = _make_creators_df()
    trend_env = AgentEnvelope(agent_name="trend_scout", status=AgentStatus.FAILED, errors=["timeout"])
    auditor_env = AgentEnvelope(agent_name="campaign_auditor", status=AgentStatus.FAILED, errors=["crash"])
    intel_env = AgentEnvelope(
        agent_name="influencer_intel",
        status=AgentStatus.OK,
        payload=InfluencerIntelOutput(
            model_version="xgb-v1",
            prediction_source="xgboost_ml",
            predictions=[
                _make_pred("c1", 50_000),
                _make_pred("c2", 40_000),
                _make_pred("c3", 30_000),
                _make_pred("c4", 20_000),
            ],
        ),
    )

    reconciled = validate_and_reconcile(
        creators_df=c_df,
        trend_env=trend_env,
        intel_env=intel_env,
        auditor_env=auditor_env,
    )
    assert reconciled.degraded is True
    assert len(reconciled.candidates) == 4
    assert all(c.effective_trend_multiplier == 1.0 for c in reconciled.candidates)
    assert all(c.risk_level == "unknown" for c in reconciled.candidates)


@pytest.mark.unit
def test_missing_influencer_intel_raises_model_unavailable():
    c_df = _make_creators_df()
    with pytest.raises(ModelUnavailableError):
        validate_and_reconcile(
            creators_df=c_df,
            trend_env=AgentEnvelope("trend_scout", AgentStatus.OK, TrendScoutOutput([], 4, {})),
            intel_env=AgentEnvelope("influencer_intel", AgentStatus.FAILED, errors=["missing model"]),
            auditor_env=AgentEnvelope("campaign_auditor", AgentStatus.OK, CampaignAuditorOutput([])),
        )


@pytest.mark.unit
def test_conflict_resolution_and_invalid_prediction_rejection():
    c_df = _make_creators_df()
    trend_env = AgentEnvelope(
        agent_name="trend_scout",
        status=AgentStatus.OK,
        payload=TrendScoutOutput(
            topics=[object()],  # non-empty marker so trend multiplier stays active
            horizon_weeks=4,
            topic_multiplier_map={},
        ),
    )
    bad_pred = CreatorPredictionItem(
        creator_id="c3",
        model_version="xgb-v1",
        prediction_source="xgboost_ml",
        predicted_views=100.0,
        predicted_views_low=200.0,  # inverted bounds!
        predicted_views_high=50.0,
        predicted_engagement=5.0,
        predicted_engagement_low=1.0,
        predicted_engagement_high=10.0,
        predicted_engagement_rate=0.05,
        trend_multiplier=1.0,
        feature_snapshot={},
        is_synthetic=True,
    )
    intel_env = AgentEnvelope(
        agent_name="influencer_intel",
        status=AgentStatus.OK,
        payload=InfluencerIntelOutput(
            model_version="xgb-v1",
            prediction_source="xgboost_ml",
            predictions=[
                _make_pred("c1", 250_000, mult=1.2),
                _make_pred("c2", 40_000, mult=1.24),
                bad_pred,
                _make_pred("c4", 60_000, mult=1.15),
            ],
        ),
    )
    auditor_env = AgentEnvelope(
        agent_name="campaign_auditor",
        status=AgentStatus.OK,
        payload=CampaignAuditorOutput(
            audits=[
                CreatorAuditItem("c1", 0.88, "high", ["bot_pattern"], 0.80, "high", ["ai_gadgets"]),
                CreatorAuditItem("c2", 0.10, "low", [], 0.20, "low", []),
                CreatorAuditItem("c3", 0.10, "low", [], 0.70, "high", []),
                CreatorAuditItem("c4", 0.12, "low", [], 0.85, "high", ["ai_gadgets"]),
            ]
        ),
    )

    reconciled = validate_and_reconcile(
        creators_df=c_df,
        trend_env=trend_env,
        intel_env=intel_env,
        auditor_env=auditor_env,
        strict_audit_filter=True,
        min_relevance_score=0.15,
    )
    conflict_types = {c["type"] for c in reconciled.conflict_resolutions}
    assert "high_views_vs_high_anomaly" in conflict_types
    assert "trend_vs_irrelevance" in conflict_types
    assert reconciled.excluded_summary["excluded_high_anomaly"] == 1
    assert reconciled.excluded_summary["excluded_invalid_prediction"] == 1
    cand_map = {c.creator_id: c for c in reconciled.candidates}
    assert "c1" not in cand_map
    assert "c3" not in cand_map
    assert cand_map["c2"].effective_trend_multiplier < 1.24
    assert "c4" in cand_map
