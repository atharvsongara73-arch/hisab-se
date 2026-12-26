"""Point-in-time, zero-leakage feature engineering for creator post prediction.

Every lag, rolling statistic, and historical prior for a post at time `t` is computed
strictly from posts published at `t_prev < t` using explicit `.shift(1)` after
chronological sorting. Current-row target metrics (`views`, `likes`, `comments`,
`shares`, `saves`, `engagement_rate`) are never included in feature columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC_FEATURE_COLS: list[str] = [
    "log_follower_count",
    "account_age_months",
    "is_sponsored_int",
    "post_dow",
    "post_month",
    "is_weekend",
    "creator_prev_post_count",
    "creator_log_lag1_views",
    "creator_log_roll5_median_views",
    "creator_log_roll10_mean_views",
    "creator_log_roll5_std_views",
    "creator_log_lag1_eng",
    "creator_log_roll5_median_eng",
    "creator_log_roll10_mean_eng",
    "creator_roll5_mean_er",
    "days_since_prev_post",
    "topic_prev_post_count",
    "topic_log_roll20_mean_views",
    "topic_log_roll20_mean_eng",
    "category_log_roll30_mean_views",
]

CATEGORICAL_FEATURE_COLS: list[str] = [
    "platform",
    "primary_category",
    "follower_tier",
    "topic",
    "content_type",
]

ALL_FEATURE_COLS: list[str] = NUMERIC_FEATURE_COLS + CATEGORICAL_FEATURE_COLS


def _prepare_base_frame(posts_df: pd.DataFrame, creators_df: pd.DataFrame) -> pd.DataFrame:
    """Merge creator attributes into posts and sort strictly chronologically."""
    join_key = "creator_id" if "creator_id" in posts_df.columns else "creator_key"
    creator_cols = [
        c
        for c in (
            join_key,
            "platform",
            "primary_category",
            "follower_tier",
            "follower_count",
            "account_age_months",
        )
        if c in creators_df.columns
    ]
    df = posts_df.merge(
        creators_df[creator_cols].drop_duplicates(subset=[join_key]),
        on=join_key,
        how="left",
        suffixes=("", "_creator"),
    )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    sort_cols = ["published_at"]
    if "external_post_id" in df.columns:
        sort_cols.append("external_post_id")
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    return df


def build_post_training_features(
    posts_df: pd.DataFrame,
    creators_df: pd.DataFrame,
) -> pd.DataFrame:
    """Construct leak-free feature matrix + log1p targets for chronological ML training."""
    join_key = "creator_id" if "creator_id" in posts_df.columns else "creator_key"
    df = _prepare_base_frame(posts_df, creators_df)

    # Targets (only used as y, never as inputs for the same row)
    df["engagement_total"] = (
        df["likes"].astype(float) + df["comments"].astype(float) + df["shares"].astype(float)
    ).clip(lower=0.0)
    df["views_float"] = df["views"].astype(float).clip(lower=0.0)
    df["log_views"] = np.log1p(df["views_float"])
    df["log_engagement"] = np.log1p(df["engagement_total"])
    df["computed_er"] = df["engagement_total"] / df["views_float"].clip(lower=1.0)

    # Point-in-time follower count: forward-fill strictly within creator (never backward fill!)
    if "follower_count_at_post" in df.columns:
        df["pit_followers"] = df.groupby(join_key, sort=False)["follower_count_at_post"].ffill()
        # Only fall back to NaN (imputed strictly on Train split) when a creator has no prior snapshot
    else:
        df["pit_followers"] = df["follower_count"].astype(float)

    df["log_follower_count"] = np.log1p(df["pit_followers"].clip(lower=0.0))
    df["account_age_months"] = df["account_age_months"].astype(float)
    df["is_sponsored_int"] = df["is_sponsored"].fillna(False).astype(int)

    # Calendar signals known at publish time
    df["post_dow"] = df["published_at"].dt.dayofweek.astype(float)
    df["post_month"] = df["published_at"].dt.month.astype(float)
    df["is_weekend"] = (df["post_dow"] >= 5).astype(float)

    # Creator-level strictly past rolling/lag features via shift(1)
    grp_c = df.groupby(join_key, sort=False)
    df["creator_prev_post_count"] = grp_c.cumcount().astype(float)

    df["creator_log_lag1_views"] = grp_c["log_views"].shift(1)
    df["creator_log_roll5_median_views"] = grp_c["log_views"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).median()
    )
    df["creator_log_roll10_mean_views"] = grp_c["log_views"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["creator_log_roll5_std_views"] = grp_c["log_views"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=2).std()
    )

    df["creator_log_lag1_eng"] = grp_c["log_engagement"].shift(1)
    df["creator_log_roll5_median_eng"] = grp_c["log_engagement"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).median()
    )
    df["creator_log_roll10_mean_eng"] = grp_c["log_engagement"].transform(
        lambda s: s.shift(1).rolling(10, min_periods=1).mean()
    )
    df["creator_roll5_mean_er"] = grp_c["computed_er"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )

    prev_ts = grp_c["published_at"].shift(1)
    df["days_since_prev_post"] = (df["published_at"] - prev_ts).dt.total_seconds() / 86400.0

    # Topic-level & category-level strictly past rolling priors
    grp_t = df.groupby("topic", sort=False)
    df["topic_prev_post_count"] = grp_t.cumcount().astype(float)
    df["topic_log_roll20_mean_views"] = grp_t["log_views"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).mean()
    )
    df["topic_log_roll20_mean_eng"] = grp_t["log_engagement"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).mean()
    )

    grp_cat = df.groupby("primary_category", sort=False)
    df["category_log_roll30_mean_views"] = grp_cat["log_views"].transform(
        lambda s: s.shift(1).rolling(30, min_periods=1).mean()
    )

    for col in CATEGORICAL_FEATURE_COLS:
        df[col] = df[col].fillna("unknown").astype(str)

    return df


def build_inference_features(
    creators_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    *,
    reference_time: pd.Timestamp | None = None,
    preferred_topics_by_creator: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Build one next-post prediction feature row per creator from history strictly up to now."""
    join_key = "creator_id" if "creator_id" in creators_df.columns else "creator_key"

    if posts_df.empty:
        ref_ts = reference_time or pd.Timestamp.now(tz="UTC")
        rows = []
        for c in creators_df.to_dict(orient="records"):
            cid = str(c[join_key])
            pref_topic = (preferred_topics_by_creator or {}).get(cid, "general")
            rows.append(
                {
                    join_key: cid,
                    "log_follower_count": float(np.log1p(max(0, int(c["follower_count"])))),
                    "account_age_months": float(c.get("account_age_months", 24.0)),
                    "is_sponsored_int": 1,
                    "post_dow": float(ref_ts.dayofweek),
                    "post_month": float(ref_ts.month),
                    "is_weekend": float(ref_ts.dayofweek >= 5),
                    "creator_prev_post_count": 0.0,
                    "creator_log_lag1_views": np.nan,
                    "creator_log_roll5_median_views": np.nan,
                    "creator_log_roll10_mean_views": np.nan,
                    "creator_log_roll5_std_views": np.nan,
                    "creator_log_lag1_eng": np.nan,
                    "creator_log_roll5_median_eng": np.nan,
                    "creator_log_roll10_mean_eng": np.nan,
                    "creator_roll5_mean_er": np.nan,
                    "days_since_prev_post": np.nan,
                    "topic_prev_post_count": 0.0,
                    "topic_log_roll20_mean_views": np.nan,
                    "topic_log_roll20_mean_eng": np.nan,
                    "category_log_roll30_mean_views": np.nan,
                    "platform": str(c.get("platform", "instagram")),
                    "primary_category": str(c.get("primary_category", "lifestyle")),
                    "follower_tier": str(c.get("follower_tier", "micro")),
                    "topic": pref_topic,
                    "content_type": "reel" if str(c.get("platform")) == "instagram" else "short",
                }
            )
        return pd.DataFrame(rows)

    hist = posts_df.copy()
    hist[join_key] = hist[join_key].astype(str)
    hist["published_at"] = pd.to_datetime(hist["published_at"], utc=True)
    hist = hist.sort_values("published_at", kind="mergesort")
    hist["engagement_total"] = (
        hist["likes"].astype(float) + hist["comments"].astype(float) + hist["shares"].astype(float)
    ).clip(lower=0.0)
    hist["log_views"] = np.log1p(hist["views"].astype(float).clip(lower=0.0))
    hist["log_engagement"] = np.log1p(hist["engagement_total"])
    hist["computed_er"] = hist["engagement_total"] / hist["views"].astype(float).clip(lower=1.0)

    ref_ts = reference_time or (hist["published_at"].max() + pd.Timedelta(days=1))

    # Precompute latest topic and category priors from full historical window
    topic_stats = (
        hist.groupby("topic", sort=False)
        .apply(
            lambda g: pd.Series(
                {
                    "count": float(len(g)),
                    "roll20_views": float(g["log_views"].tail(20).mean()),
                    "roll20_eng": float(g["log_engagement"].tail(20).mean()),
                }
            ),
            include_groups=False,
        )
        .to_dict(orient="index")
    )

    c_cat_map = dict(zip(creators_df[join_key].astype(str), creators_df["primary_category"].astype(str)))
    hist["primary_category"] = hist[join_key].map(c_cat_map).fillna("unknown")
    cat_stats = (
        hist.groupby("primary_category", sort=False)["log_views"]
        .apply(lambda s: float(s.tail(30).mean()))
        .to_dict()
    )

    hist_by_creator = {cid: g for cid, g in hist.groupby(join_key, sort=False)}
    rows = []
    for c in creators_df.to_dict(orient="records"):
        cid = str(c[join_key])
        g = hist_by_creator.get(cid)
        cat = str(c.get("primary_category", "lifestyle"))
        platform = str(c.get("platform", "instagram"))

        if g is not None and not g.empty:
            prev_count = float(len(g))
            log_lag1_v = float(g["log_views"].iloc[-1])
            log_med5_v = float(g["log_views"].tail(5).median())
            log_mean10_v = float(g["log_views"].tail(10).mean())
            log_std5_v = float(g["log_views"].tail(5).std()) if len(g) >= 2 else np.nan
            log_lag1_e = float(g["log_engagement"].iloc[-1])
            log_med5_e = float(g["log_engagement"].tail(5).median())
            log_mean10_e = float(g["log_engagement"].tail(10).mean())
            mean5_er = float(g["computed_er"].tail(5).mean())
            days_since = float((ref_ts - g["published_at"].iloc[-1]).total_seconds() / 86400.0)
            most_common_topic = str(g["topic"].mode().iloc[0])
            most_common_ctype = str(g["content_type"].mode().iloc[0])
        else:
            prev_count = 0.0
            log_lag1_v = log_med5_v = log_mean10_v = log_std5_v = np.nan
            log_lag1_e = log_med5_e = log_mean10_e = mean5_er = np.nan
            days_since = np.nan
            most_common_topic = "general"
            most_common_ctype = "reel" if platform == "instagram" else "short"

        chosen_topic = (preferred_topics_by_creator or {}).get(cid, most_common_topic)
        t_stat = topic_stats.get(chosen_topic, {})

        rows.append(
            {
                join_key: cid,
                "log_follower_count": float(np.log1p(max(0, int(c["follower_count"])))),
                "account_age_months": float(c.get("account_age_months", 24.0)),
                "is_sponsored_int": 1,  # Campaign deliverables are sponsored posts
                "post_dow": float(ref_ts.dayofweek),
                "post_month": float(ref_ts.month),
                "is_weekend": float(ref_ts.dayofweek >= 5),
                "creator_prev_post_count": prev_count,
                "creator_log_lag1_views": log_lag1_v,
                "creator_log_roll5_median_views": log_med5_v,
                "creator_log_roll10_mean_views": log_mean10_v,
                "creator_log_roll5_std_views": log_std5_v,
                "creator_log_lag1_eng": log_lag1_e,
                "creator_log_roll5_median_eng": log_med5_e,
                "creator_log_roll10_mean_eng": log_mean10_e,
                "creator_roll5_mean_er": mean5_er,
                "days_since_prev_post": days_since,
                "topic_prev_post_count": float(t_stat.get("count", 0.0)),
                "topic_log_roll20_mean_views": float(t_stat.get("roll20_views", np.nan)),
                "topic_log_roll20_mean_eng": float(t_stat.get("roll20_eng", np.nan)),
                "category_log_roll30_mean_views": float(cat_stats.get(cat, np.nan)),
                "platform": platform,
                "primary_category": cat,
                "follower_tier": str(c.get("follower_tier", "micro")),
                "topic": chosen_topic,
                "content_type": most_common_ctype,
            }
        )

    return pd.DataFrame(rows)
