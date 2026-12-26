"""Unit tests for YouTube collector helpers, disk cache, eval metrics, and Phase 1 baselines."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from app.core.config import Settings
from data.collect_youtube import (
    YouTubeAPIClient,
    discover_channel_ids,
    extract_hashtags,
    load_and_validate_api_key,
    parse_iso8601_duration_seconds,
    select_best_channels,
)
from eval.baselines import MostFollowedBaseline, UsualResultBaseline
from eval.metrics import (
    bootstrap_creator_ci,
    bootstrap_creator_diff_ci,
    check_range_requirement,
    interval_coverage,
    interval_width,
    mae,
    pinball_loss,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("PT3M0S", 180),
        ("PT3M1S", 181),
        ("PT59S", 59),
        ("PT1H2M3S", 3723),
        ("P1DT2H", 93600),
        ("P0D", 0),
        ("", 0),
        (None, 0),
    ],
)
def test_iso8601_duration_parser(raw, expected):
    assert parse_iso8601_duration_seconds(raw) == expected


@pytest.mark.unit
def test_extract_hashtags_dedupes():
    tags = extract_hashtags("Best Phone #Tech #INDIA #tech", "Check #Review and #review")
    assert tags == ["#tech", "#india", "#review"]


@pytest.mark.unit
def test_select_best_channels_covers_all_5_bands_and_min_15_mega():
    qualifying = []
    tiers = [
        ("nano", 40),
        ("micro", 90),
        ("mid", 100),
        ("macro", 80),
        ("mega", 25),
    ]
    idx = 0
    for tier, count in tiers:
        for _ in range(count):
            idx += 1
            qualifying.append(
                {
                    "channel_id": f"UC_{idx}",
                    "follower_tier": tier,
                    "qualifying_videos": 60 + (idx % 20),
                    "span_days": 400,
                }
            )
    selected, dropped = select_best_channels(qualifying, target_total=250, min_mega=15)
    assert len(selected) == 250
    assert dropped == len(qualifying) - 250
    counts = pd.Series([c["follower_tier"] for c in selected]).value_counts().to_dict()
    for tier, _ in tiers:
        assert counts.get(tier, 0) > 0
    assert counts["mega"] >= 15


@pytest.mark.unit
def test_youtube_client_disk_cache_never_stores_api_key(tmp_path: Path):
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.headers.get("X-Goog-Api-Key") == "SECRET_TEST_KEY_123"
        return httpx.Response(200, json={"items": [{"id": "UC_1"}]})

    yt = YouTubeAPIClient("SECRET_TEST_KEY_123", cache_dir=tmp_path)
    yt.client.close()
    yt.client = httpx.Client(
        base_url="https://www.googleapis.com/youtube/v3",
        headers={"X-Goog-Api-Key": "SECRET_TEST_KEY_123"},
        transport=httpx.MockTransport(handler),
    )

    r1 = yt.get("channels", {"part": "statistics", "id": "UC_1"})
    r2 = yt.get("channels", {"id": "UC_1", "part": "statistics"})  # reordered params -> cache hit!
    yt.close()

    assert r1 == r2
    assert calls["count"] == 1
    assert yt.live_calls["channels"] == 1
    assert yt.cache_hits["channels"] == 1
    assert yt.quota_units_spent == 1

    cache_files = list(tmp_path.rglob("*.json"))
    assert len(cache_files) == 1
    assert "SECRET_TEST_KEY_123" not in cache_files[0].read_text(encoding="utf-8")


@pytest.mark.unit
def test_metrics_and_1000_resample_creator_bootstrap_ci():
    rng = np.random.default_rng(7)
    rows = []
    for cid in range(25):
        bias = rng.normal(0.0, 0.25)
        for _ in range(10):
            y = bias + rng.normal(0.0, 0.3)
            rows.append({"channel_id": f"UC_{cid}", "y_true": y, "y_pred": 0.0, "low": -0.6, "high": 0.6})
    df = pd.DataFrame(rows)

    assert np.isclose(mae([1, 2, 3], [1, 3, 1]), 1.0)
    assert np.isclose(interval_coverage([0, 1, 2, 3], [0, 0, 0, 0], [2, 2, 2, 2]), 0.75)
    assert np.isclose(interval_width([0, 1], [2, 5])["mean_width"], 3.0)
    assert pinball_loss([1.0], [0.0], 0.90) > pinball_loss([1.0], [0.0], 0.10)

    check = check_range_requirement(0.80, 1.1, baseline_mean_width=1.4)
    assert check["coverage_in_75_85_pct"] is True
    assert check["narrower_than_baseline"] is True

    ci = bootstrap_creator_ci(df, lambda sub: mae(sub["y_true"], sub["y_pred"]), n_resamples=1000, seed=42)
    assert ci.n_creators == 25
    assert ci.n_resamples == 1000
    assert ci.ci_low <= ci.point_estimate <= ci.ci_high

    diff_ci = bootstrap_creator_diff_ci(
        df,
        lambda sub: mae(sub["y_true"], sub["y_pred"]),
        lambda sub: mae(sub["y_true"], sub["y_true"]),  # oracle MAE = 0
        n_resamples=1000,
        seed=42,
    )
    assert diff_ci.ci_low > 0.0


@pytest.mark.unit
def test_usual_result_and_most_followed_baselines_use_config():
    rng = np.random.default_rng(11)
    train_df = pd.DataFrame(
        {
            "channel_id": [f"UC_{i % 10}" for i in range(200)],
            "target_log_ratio": rng.normal(0.0, 0.5, size=200),
            "usual_views": np.full(200, 10_000.0),
        }
    )
    test_df = pd.DataFrame(
        {
            "channel_id": [f"UC_{i % 5}" for i in range(50)],
            "target_log_ratio": rng.normal(0.0, 0.5, size=50),
            "usual_views": np.full(50, 10_000.0),
        }
    )
    bl = UsualResultBaseline().fit(train_df)
    res_1 = bl.evaluate(test_df, n_resamples=200, seed=1)

    # Verify interval bounds depend strictly on TRAIN (mutating test doesn't shift bounds)
    test_extreme = test_df.copy()
    test_extreme["target_log_ratio"] = 50.0
    res_2 = bl.evaluate(test_extreme, n_resamples=200, seed=1)
    assert res_1["interval_bounds_log_ratio"] == res_2["interval_bounds_log_ratio"]
    assert res_1["interval_bounds_log_ratio"]["mid"] == 0.0

    # Verify MostFollowedBaseline respects configurable limits (no hardcoded caps!)
    creators_df = pd.DataFrame(
        [
            {"channel_id": "M1", "subscriber_count": 3_000_000},
            {"channel_id": "M2", "subscriber_count": 2_000_000},
            {"channel_id": "A1", "subscriber_count": 500_000},
            {"channel_id": "A2", "subscriber_count": 300_000},
            {"channel_id": "B1", "subscriber_count": 100_000},
            {"channel_id": "B2", "subscriber_count": 80_000},
        ]
    )
    custom_settings = Settings(fixed_budget_inr=600_000, max_mega_creators=1, min_creators=4)
    portfolio = MostFollowedBaseline(settings=custom_settings).select_portfolio(creators_df)
    assert portfolio["budget_inr"] == 600_000
    assert portfolio["mega_creator_count"] <= 1
    assert portfolio["total_spend_inr"] <= 600_000
    assert all(a["total_cost_inr"] <= int(600_000 * 0.35) for a in portfolio["allocations"])


@pytest.mark.unit
@pytest.mark.parametrize(
    "env_content",
    [
        "",
        "YOUTUBE_API_KEY=\n",
        "YOUTUBE_API_KEY=PASTE_YOUR_KEY_HERE\n",
        "YOUTUBE_API_KEY=YOUR_API_KEY_HERE\n",
    ],
)
def test_api_key_placeholder_guard(tmp_path: Path, monkeypatch, env_content: str):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text(env_content, encoding="utf-8")
    with pytest.raises(SystemExit, match="PASTE_YOUR_KEY_HERE"):
        load_and_validate_api_key(env_file)


@pytest.mark.unit
def test_discover_channel_ids_breadth_first(tmp_path: Path):
    seen_calls: list[tuple[str, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        q = request.url.params.get("q", "")
        token = request.url.params.get("pageToken")
        seen_calls.append((q, token))
        suffix = "p2" if token else "p1"
        return httpx.Response(
            200,
            json={
                "items": [{"id": {"channelId": f"UC_{q}_{suffix}"}}],
                "nextPageToken": "tok2" if not token else None,
            },
        )

    yt = YouTubeAPIClient("FAKE_UNIT_TEST_TOKEN", cache_dir=tmp_path)
    yt.client.close()
    yt.client = httpx.Client(
        base_url="https://www.googleapis.com/youtube/v3",
        headers={"X-Goog-Api-Key": "FAKE_UNIT_TEST_TOKEN"},
        transport=httpx.MockTransport(handler),
    )
    channels, stats = discover_channel_ids(
        yt,
        [("tech_reviews", "q1"), ("gaming", "q2")],
        pages_per_query=2,
        target_pool_size=10,
    )
    yt.close()

    # Breadth-first order: page 1 for ALL queries before page 2 for any query
    assert seen_calls == [("q1", None), ("q2", None), ("q1", "tok2"), ("q2", "tok2")]
    assert len(channels) == 4
    assert stats["queries_executed"] == 4

