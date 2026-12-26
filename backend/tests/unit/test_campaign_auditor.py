"""Unit tests for Campaign Auditor anomaly detection and brief relevance scoring."""

from datetime import date

import pytest

from app.agents.base import CampaignContext
from app.agents.campaign_auditor import CampaignAuditorAgent
from app.core.constants import AgentStatus


@pytest.mark.unit
def test_auditor_detects_injected_anomalies_and_ranks_relevance(synthetic_csv_dfs):
    creators_df, posts_df, eval_df = synthetic_csv_dfs
    c_df = creators_df.rename(columns={"creator_key": "creator_id"}).copy()
    p_df = posts_df.rename(columns={"creator_key": "creator_id"}).copy()

    ctx = CampaignContext(
        campaign_id="camp-audit",
        name="Winter AI Earbuds",
        brief="Promote AI-powered wireless earbuds with active noise cancellation to tech and fitness enthusiasts.",
        target_topics=("ai_gadgets", "wireless_audio", "fitness_tech"),
        target_categories=("technology", "fitness"),
        keywords=("earbuds", "audio", "ai", "workout"),
        objective="balanced",
        budget_inr=1_000_000,
        start_date=date(2027, 1, 5),
        duration_weeks=4,
    )

    env = CampaignAuditorAgent().run(c_df, p_df, ctx)
    assert env.status == AgentStatus.OK
    audits = {a.creator_id: a for a in env.payload.audits}

    # Check recall against eval-only ground truth (never exposed to agent)
    injected_ids = set(eval_df[eval_df["is_injected_anomaly"]]["creator_key"])
    normal_ids = set(eval_df[~eval_df["is_injected_anomaly"]]["creator_key"])

    avg_anom_injected = sum(audits[i].anomaly_score for i in injected_ids) / len(injected_ids)
    avg_anom_normal = sum(audits[i].anomaly_score for i in normal_ids) / len(normal_ids)
    flagged_injected = sum(1 for i in injected_ids if audits[i].risk_level in ("medium", "high"))

    assert avg_anom_injected > avg_anom_normal + 0.35
    assert flagged_injected / len(injected_ids) >= 0.80

    # Check brief relevance separates tech/fitness creators from food/beauty creators
    tech_ids = set(c_df[c_df["primary_category"] == "technology"]["creator_id"])
    beauty_ids = set(c_df[c_df["primary_category"] == "beauty"]["creator_id"])
    avg_rel_tech = sum(audits[i].relevance_score for i in tech_ids) / len(tech_ids)
    avg_rel_beauty = sum(audits[i].relevance_score for i in beauty_ids) / len(beauty_ids)
    assert avg_rel_tech > avg_rel_beauty + 0.25
