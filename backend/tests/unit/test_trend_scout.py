"""Unit tests for Trend Scout Agent 4-week forecasting."""

from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from app.agents.base import CampaignContext
from app.agents.trend_scout import TrendScoutAgent
from app.core.constants import AgentStatus


def _make_context() -> CampaignContext:
    return CampaignContext(
        campaign_id="camp-1",
        name="AI Earbuds Launch",
        brief="Launch AI wireless earbuds for commuters",
        target_topics=("ai_gadgets",),
        target_categories=("technology",),
        keywords=("ai", "earbuds"),
        objective="balanced",
        budget_inr=1_000_000,
        start_date=date(2027, 1, 5),
        duration_weeks=4,
    )


@pytest.mark.unit
def test_trend_scout_ranks_rising_above_declining():
    start = datetime(2026, 1, 5, tzinfo=UTC)
    rows = []
    for wk in range(24):
        ts = start + timedelta(days=wk * 7)
        # Rising topic: grows steeply
        rows.append(
            {
                "published_at": ts,
                "topic": "ai_gadgets",
                "views": 1000 + wk * 600,
                "likes": 60 + wk * 35,
                "comments": 8 + wk * 4,
                "shares": 5 + wk * 2,
                "is_synthetic": True,
            }
        )
        # Declining topic: shrinks steeply
        rows.append(
            {
                "published_at": ts,
                "topic": "legacy_accessories",
                "views": max(500, 15000 - wk * 550),
                "likes": max(20, 400 - wk * 15),
                "comments": 5,
                "shares": 2,
                "is_synthetic": True,
            }
        )

    df = pd.DataFrame(rows)
    agent = TrendScoutAgent(horizon_weeks=4, min_history_weeks=8)
    env = agent.run(df, _make_context())

    assert env.status == AgentStatus.OK
    assert env.payload is not None
    by_topic = {t.topic: t for t in env.payload.topics}
    assert by_topic["ai_gadgets"].trend_score > by_topic["legacy_accessories"].trend_score
    assert by_topic["ai_gadgets"].brief_alignment_score == 1.0
    assert len(by_topic["ai_gadgets"].weekly_forecast) == 4
    for pt in by_topic["ai_gadgets"].weekly_forecast:
        assert pt.confidence_low <= pt.predicted_volume <= pt.confidence_high


@pytest.mark.unit
def test_trend_scout_sparse_history_degrades_gracefully():
    start = datetime(2026, 11, 1, tzinfo=UTC)
    df = pd.DataFrame(
        [
            {
                "published_at": start + timedelta(days=i * 7),
                "topic": "niche_topic",
                "views": 2000,
                "likes": 100,
                "comments": 10,
                "shares": 5,
                "is_synthetic": True,
            }
            for i in range(4)
        ]
    )
    env = TrendScoutAgent(horizon_weeks=4, min_history_weeks=8).run(df, _make_context())
    assert env.status == AgentStatus.DEGRADED
    assert len(env.warnings) >= 1
    assert len(env.payload.topics[0].weekly_forecast) == 4
