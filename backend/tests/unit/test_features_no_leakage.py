"""Unit tests guaranteeing zero future-to-past data leakage in feature engineering."""

import numpy as np
import pandas as pd
import pytest

from app.ml.features import ALL_FEATURE_COLS, NUMERIC_FEATURE_COLS, build_post_training_features


@pytest.mark.unit
def test_no_current_target_columns_in_features():
    forbidden = {"views", "likes", "comments", "shares", "saves", "engagement_rate", "log_views", "log_engagement"}
    assert forbidden.isdisjoint(set(ALL_FEATURE_COLS))


@pytest.mark.unit
def test_future_spike_does_not_change_past_features(synthetic_csv_dfs):
    creators_df, posts_df, _ = synthetic_csv_dfs
    sub_creators = creators_df.head(5).copy()
    sub_posts = posts_df[posts_df["creator_key"].isin(sub_creators["creator_key"])].copy()
    sub_posts = sub_posts.sort_values("published_at").reset_index(drop=True)

    baseline_feats = build_post_training_features(sub_posts, sub_creators)

    # Mutate the last 20% of posts with extreme target spikes
    mutated_posts = sub_posts.copy()
    cutoff_idx = int(len(mutated_posts) * 0.80)
    mutated_posts.loc[cutoff_idx:, "views"] = mutated_posts.loc[cutoff_idx:, "views"] * 1000
    mutated_posts.loc[cutoff_idx:, "likes"] = mutated_posts.loc[cutoff_idx:, "likes"] * 1000
    mutated_posts.loc[cutoff_idx:, "follower_count_at_post"] = 99_999_999

    mutated_feats = build_post_training_features(mutated_posts, sub_creators)

    # Strictly past rows (< cutoff_idx): ALL numeric features must be bit-for-bit identical
    check_cols = NUMERIC_FEATURE_COLS
    base_past = baseline_feats.iloc[:cutoff_idx][check_cols].reset_index(drop=True)
    mut_past = mutated_feats.iloc[:cutoff_idx][check_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(base_past, mut_past, check_exact=True)

    # At cutoff_idx itself: all lagged/rolling features (excluding current-row pit follower snapshot) must stay identical
    lag_cols = [c for c in NUMERIC_FEATURE_COLS if c != "log_follower_count"]
    pd.testing.assert_series_equal(
        baseline_feats.iloc[cutoff_idx][lag_cols],
        mutated_feats.iloc[cutoff_idx][lag_cols],
        check_exact=True,
    )
    assert np.isfinite(baseline_feats["log_views"].to_numpy()).all()
