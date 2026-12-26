"""Strict no-leakage target construction and allowed-history feature helpers.

Rules enforced here:
- Result measure = views.
- Prediction date = video `published_at`.
- Allowed earlier posts for creator `c` = posts of `c` published `>= 7 days` BEFORE `published_at`.
- `usual` = median `views` of the latest 10 allowed earlier posts.
- Target = log((views + 1) / (usual + 1)) (natural log).
- Later `subscriber_count` (or `follower_count`) collected at snapshot time is NEVER a model input.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

USUAL_WINDOW_POSTS = 10
MIN_MATURITY_LAG_DAYS = 7

# Fields strictly forbidden as model inputs to prevent temporal / target leakage.
FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset(
    {
        "subscriber_count",
        "follower_count",
        "follower_tier",
        "views",
        "likes",
        "comments",
        "shares",
        "saves",
        "engagement_rate",
        "collected_at",
        "usual_views",
        "target_log_ratio",
        "y",
    }
)


def assert_no_forbidden_features(feature_cols: Iterable[str]) -> None:
    """Fail immediately if any snapshot, current-target, or future column enters features."""
    bad = sorted(set(feature_cols) & FORBIDDEN_FEATURE_COLS)
    if bad:
        raise ValueError(
            f"Leakage guard triggered! Forbidden feature column(s) detected: {bad}"
        )


def compute_usual_and_target(
    df: pd.DataFrame,
    *,
    creator_col: str = "channel_id",
    time_col: str = "published_at",
    views_col: str = "views",
    lag_days: int = MIN_MATURITY_LAG_DAYS,
    window: int = USUAL_WINDOW_POSTS,
) -> pd.DataFrame:
    """Compute leak-free `usual_views`, `prior_allowed_count`, and `target_log_ratio`.

    For each row published at time `t`, only rows of the SAME creator published at
    `t_prev <= t - lag_days` (strictly 7+ days earlier by default) are visible.
    Uses a sorted two-pointer sweep per creator for exactness and O(N log N) speed.
    """
    required = {creator_col, time_col, views_col}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DataFrame missing required columns: {sorted(missing)}")

    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True)
    # Deterministic chronological sort preserving original index mapping afterward
    out["_orig_order"] = np.arange(len(out))
    sort_cols = [creator_col, time_col]
    if "video_id" in out.columns:
        sort_cols.append("video_id")
    out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    lag_ns = int(lag_days * 86400 * 1_000_000_000)

    n = len(out)
    usual_arr = np.full(n, np.nan, dtype=float)
    allowed_count_arr = np.zeros(n, dtype=np.int64)
    allowed_mean_log_views = np.full(n, np.nan, dtype=float)
    allowed_std_log_views = np.full(n, np.nan, dtype=float)
    allowed_days_since = np.full(n, np.nan, dtype=float)

    ts_ns_all = out[time_col].astype("int64").to_numpy()
    views_all = out[views_col].astype(float).clip(lower=0.0).to_numpy()
    log_views_all = np.log1p(views_all)

    for _cid, idx_series in out.groupby(creator_col, sort=False).groups.items():
        idxs = np.asarray(idx_series, dtype=np.int64)
        # Groups are already sorted chronologically because `out` is sorted
        c_ts = ts_ns_all[idxs]
        c_views = views_all[idxs]
        c_log_views = log_views_all[idxs]

        # right pointer tracks exclusive end of posts with ts <= c_ts[i] - lag_ns
        right = 0
        for i in range(len(idxs)):
            cutoff_ts = c_ts[i] - lag_ns
            while right < i and c_ts[right] <= cutoff_ts:
                right += 1

            row_pos = idxs[i]
            allowed_count_arr[row_pos] = right
            if right > 0:
                start = max(0, right - window)
                win_views = c_views[start:right]
                win_log_views = c_log_views[start:right]
                usual_arr[row_pos] = float(np.median(win_views))
                allowed_mean_log_views[row_pos] = float(np.mean(win_log_views))
                if len(win_log_views) >= 2:
                    allowed_std_log_views[row_pos] = float(np.std(win_log_views, ddof=0))
                allowed_days_since[row_pos] = float((c_ts[i] - c_ts[right - 1]) / (86400.0 * 1e9))

    out["usual_views"] = usual_arr
    out["prior_allowed_count"] = allowed_count_arr
    out["allowed_mean_log_views"] = allowed_mean_log_views
    out["allowed_std_log_views"] = allowed_std_log_views
    out["allowed_days_since_last_mature_post"] = allowed_days_since

    # Target: natural log((views + 1) / (usual + 1)), NaN when no allowed earlier post exists
    with np.errstate(divide="ignore", invalid="ignore"):
        out["target_log_ratio"] = np.where(
            np.isfinite(out["usual_views"]),
            np.log((views_all + 1.0) / (out["usual_views"].to_numpy() + 1.0)),
            np.nan,
        )

    # Restore original row ordering
    out = out.sort_values("_orig_order", kind="mergesort").drop(columns=["_orig_order"]).reset_index(drop=True)
    return out


def build_safe_prediction_features(df_with_targets: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Return minimal Phase 1 leak-free feature matrix containing zero snapshot/future columns."""
    out = df_with_targets.copy()
    pub = pd.to_datetime(out["published_at"], utc=True)

    feat_dict: dict[str, pd.Series | np.ndarray] = {
        "prior_allowed_count": out["prior_allowed_count"].astype(float),
        "allowed_mean_log_views": out["allowed_mean_log_views"].astype(float),
        "allowed_std_log_views": out["allowed_std_log_views"].astype(float),
        "allowed_days_since_last_mature_post": out["allowed_days_since_last_mature_post"].astype(float),
        "post_dow": pub.dt.dayofweek.astype(float),
        "post_month": pub.dt.month.astype(float),
        "is_weekend": (pub.dt.dayofweek >= 5).astype(float),
    }
    if "duration_seconds" in out.columns:
        feat_dict["duration_seconds"] = out["duration_seconds"].astype(float)
    if "title" in out.columns:
        feat_dict["title_len"] = out["title"].fillna("").astype(str).str.len().astype(float)
    if "tags" in out.columns:
        feat_dict["tag_count"] = out["tags"].apply(
            lambda t: float(len(t)) if isinstance(t, (list, tuple, np.ndarray)) else 0.0
        )

    feature_df = pd.DataFrame(feat_dict, index=out.index)
    feature_cols = list(feature_df.columns)
    assert_no_forbidden_features(feature_cols)
    return feature_df, feature_cols
