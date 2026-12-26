"""Failing-on-leakage tests for Phase 1 target construction, features, and evaluation splits."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.splits import (
    EvaluationSplitBundle,
    assert_split_integrity,
    build_evaluation_splits,
    load_unseen_creators,
)
from eval.targets import (
    FORBIDDEN_FEATURE_COLS,
    assert_no_forbidden_features,
    build_safe_prediction_features,
    compute_usual_and_target,
)


def _make_single_creator_timeline() -> pd.DataFrame:
    """Create 14 posts for one creator with exact day spacing around prediction date."""
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    # 12 posts spaced 10 days apart before day 120, then 1 post at day 115 (5 days before!),
    # then target post at day 120, then 1 future post at day 130.
    offsets = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 113, 115, 120, 130]
    views = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 50_000, 1500, 999_999]
    rows = []
    for idx, (off, v) in enumerate(zip(offsets, views)):
        rows.append(
            {
                "channel_id": "UC_TEST_1",
                "subscriber_count": 250_000,
                "video_id": f"vid_{idx:02d}",
                "published_at": base + timedelta(days=off),
                "title": f"Tech Review Video {idx}",
                "tags": ["tech", "review"],
                "duration_seconds": 600,
                "views": v,
                "likes": max(1, v // 20),
                "comments": max(0, v // 200),
                "collected_at": datetime(2026, 12, 20, 0, 0, tzinfo=UTC),
            }
        )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_exact_7day_lag_and_latest_10_window():
    df = _make_single_creator_timeline()
    out = compute_usual_and_target(df)

    # Row vid_13 is at day 120. Cutoff = day 113 (EXACTLY 7.0 days earlier!).
    # Allowed posts: day 0..100 (11 posts) + day 113 (12th post).
    # Excluded: day 115 (5 days earlier!), day 120 (self), day 130 (future).
    # Latest 10 allowed = days [20, 30, 40, 50, 60, 70, 80, 90, 100, 113] -> views 300..1200.
    row_13 = out[out["video_id"] == "vid_13"].iloc[0]
    assert row_13["prior_allowed_count"] == 12
    expected_usual = float(np.median([300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200]))
    assert row_13["usual_views"] == expected_usual
    expected_y = float(np.log((1500.0 + 1.0) / (expected_usual + 1.0)))
    assert np.isclose(row_13["target_log_ratio"], expected_y, atol=1e-12)

    # First post has zero allowed history -> usual & target must be NaN
    row_00 = out[out["video_id"] == "vid_00"].iloc[0]
    assert row_00["prior_allowed_count"] == 0
    assert np.isnan(row_00["usual_views"])
    assert np.isnan(row_00["target_log_ratio"])


@pytest.mark.unit
def test_boundary_6d_23h_59m_is_excluded():
    base = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    df = pd.DataFrame(
        [
            {
                "channel_id": "UC_B",
                "subscriber_count": 50_000,
                "video_id": "early_ok",
                "published_at": base,
                "views": 1000,
            },
            {
                "channel_id": "UC_B",
                "subscriber_count": 50_000,
                "video_id": "just_under_7d",
                "published_at": base + timedelta(days=3, seconds=60),  # 6d 23h 59m before target!
                "views": 9_999_999,
            },
            {
                "channel_id": "UC_B",
                "subscriber_count": 50_000,
                "video_id": "target",
                "published_at": base + timedelta(days=10),
                "views": 1200,
            },
        ]
    )
    out = compute_usual_and_target(df)
    target = out[out["video_id"] == "target"].iloc[0]
    assert target["prior_allowed_count"] == 1
    assert target["usual_views"] == 1000.0


@pytest.mark.unit
def test_mutating_recent_lt7d_future_oldest11_and_subscribers_zero_leak():
    df = _make_single_creator_timeline()
    base_out = compute_usual_and_target(df)
    base_feats, feature_cols = build_safe_prediction_features(base_out)
    assert_no_forbidden_features(feature_cols)

    # Mutate:
    # 1) vid_00, vid_01 (11th and 12th oldest before vid_13 — outside latest-10 window!)
    # 2) vid_12 (published 5 days before vid_13 — forbidden <7d window!)
    # 3) vid_14 (future post after vid_13!)
    # 4) subscriber_count multiplied by 1000 (snapshot column must never enter features!)
    mutated = df.copy()
    mutated.loc[mutated["video_id"].isin(["vid_00", "vid_01", "vid_12", "vid_14"]), "views"] = 77_777_777
    mutated["subscriber_count"] = mutated["subscriber_count"] * 1000

    mut_out = compute_usual_and_target(mutated)
    mut_feats, _ = build_safe_prediction_features(mut_out)

    idx_13 = base_out.index[base_out["video_id"] == "vid_13"][0]
    assert base_out.loc[idx_13, "usual_views"] == mut_out.loc[idx_13, "usual_views"]
    assert base_out.loc[idx_13, "target_log_ratio"] == mut_out.loc[idx_13, "target_log_ratio"]
    pd.testing.assert_series_equal(
        base_feats.loc[idx_13],
        mut_feats.loc[idx_13],
        check_exact=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize("bad_col", sorted(FORBIDDEN_FEATURE_COLS))
def test_forbidden_features_guard_raises(bad_col: str):
    with pytest.raises(ValueError, match="Leakage guard triggered"):
        assert_no_forbidden_features(["prior_allowed_count", bad_col])


@pytest.mark.unit
def test_maturity_cutoff_date_splits_and_unseen_isolation(tmp_path: Path):
    collected_at = datetime(2026, 12, 20, 0, 0, tzinfo=UTC)
    # Generate 20 creators spanning 400 days up to collected_at
    rows = []
    for c_idx in range(20):
        for day_off in range(0, 400, 10):
            pub = collected_at - timedelta(days=399 - day_off)
            rows.append(
                {
                    "channel_id": f"UC_{c_idx:02d}",
                    "subscriber_count": (c_idx + 1) * 50_000,
                    "video_id": f"v_{c_idx}_{day_off}",
                    "published_at": pub,
                    "views": 1000 + day_off * 10,
                    "collected_at": collected_at,
                }
            )
    df = pd.DataFrame(rows)
    unseen_path = tmp_path / "unseen_creators.json"
    bundle = build_evaluation_splits(df, unseen_path=unseen_path, unseen_fraction=0.10, unseen_seed=2027)

    assert unseen_path.exists()
    saved_unseen = load_unseen_creators(unseen_path)
    assert len(saved_unseen) == 2  # 10% of 20
    assert saved_unseen == bundle.unseen_creator_ids

    expected_cutoff = pd.Timestamp(collected_at) - pd.Timedelta(days=30)
    assert bundle.maturity_cutoff == expected_cutoff
    assert len(bundle.immature_excluded) > 0
    assert bundle.immature_excluded["published_at"].min() > expected_cutoff
    assert bundle.test_all["published_at"].max() <= expected_cutoff
    assert bundle.tuning["published_at"].max() < bundle.test_start
    assert bundle.train["published_at"].max() < bundle.tuning_start
    assert set(bundle.train["channel_id"]).isdisjoint(saved_unseen)
    assert set(bundle.tuning["channel_id"]).isdisjoint(saved_unseen)
    assert set(bundle.test_unseen["channel_id"]) == saved_unseen
    assert set(bundle.test_seen["channel_id"]).isdisjoint(saved_unseen)


@pytest.mark.unit
def test_assert_split_integrity_catches_unseen_leak():
    now = pd.Timestamp("2026-12-01", tz="UTC")
    leaked_train = pd.DataFrame({"channel_id": ["UC_UNSEEN"], "published_at": [now - pd.Timedelta(days=200)]})
    empty = pd.DataFrame(columns=["channel_id", "published_at"])
    bad = EvaluationSplitBundle(
        collected_at_anchor=now,
        maturity_cutoff=now - pd.Timedelta(days=30),
        test_start=now - pd.Timedelta(days=86),
        tuning_start=now - pd.Timedelta(days=142),
        unseen_creator_ids=frozenset({"UC_UNSEEN"}),
        train=leaked_train,
        tuning=empty,
        test_all=empty,
        test_seen=empty,
        test_unseen=empty,
        immature_excluded=empty,
    )
    with pytest.raises(AssertionError, match="Unseen creators leaked into train split"):
        assert_split_integrity(bad)
