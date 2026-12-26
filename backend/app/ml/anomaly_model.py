"""Hybrid IsolationForest + peer-normalized statistical anomaly detector for creators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

from app.core.constants import RiskLevel


def build_creator_behavior_features(
    creators_df: pd.DataFrame,
    posts_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute creator-level engagement & posting-cadence anomaly signals."""
    join_key = "creator_id" if "creator_id" in creators_df.columns else "creator_key"
    p = posts_df.copy()
    p[join_key] = p[join_key].astype(str)
    p["published_at"] = pd.to_datetime(p["published_at"], utc=True)
    p["views_f"] = p["views"].astype(float).clip(lower=1.0)
    p["likes_f"] = p["likes"].astype(float).clip(lower=0.0)
    p["comments_f"] = p["comments"].astype(float).clip(lower=0.0)
    p["shares_f"] = p["shares"].astype(float).clip(lower=0.0)
    p["like_view_ratio"] = p["likes_f"] / p["views_f"]
    p["comment_like_ratio"] = p["comments_f"] / p["likes_f"].clip(lower=1.0)
    p["share_like_ratio"] = p["shares_f"] / p["likes_f"].clip(lower=1.0)
    p["er"] = (p["likes_f"] + p["comments_f"] + p["shares_f"]) / p["views_f"]

    # High-view post with near-zero comments indicator
    tier_map = dict(zip(creators_df[join_key].astype(str), creators_df["follower_tier"].astype(str)))
    p["follower_tier"] = p[join_key].map(tier_map).fillna("micro")
    p["low_comment_high_like"] = ((p["likes_f"] >= 100) & (p["comments_f"] <= 3)).astype(float)

    rows = []
    posts_by_creator = {cid: g.sort_values("published_at") for cid, g in p.groupby(join_key)}

    for c in creators_df.to_dict(orient="records"):
        cid = str(c[join_key])
        tier = str(c.get("follower_tier", "micro"))
        g = posts_by_creator.get(cid)
        if g is None or len(g) < 3:
            rows.append(
                {
                    join_key: cid,
                    "follower_tier": tier,
                    "post_count": 0 if g is None else len(g),
                    "mean_er": 0.0,
                    "like_view_ratio": 0.0,
                    "comment_like_ratio": 0.05,
                    "share_like_ratio": 0.05,
                    "view_cv": 0.5,
                    "view_spike_ratio": 1.0,
                    "low_comment_high_like_rate": 0.0,
                    "max_3d_burst_frac": 0.0,
                }
            )
            continue

        mean_v = float(g["views_f"].mean())
        med_v = float(g["views_f"].median())
        std_v = float(g["views_f"].std()) if len(g) > 1 else 0.0
        view_cv = std_v / max(mean_v, 1.0)
        view_spike = float(g["views_f"].quantile(0.95) / max(med_v, 1.0))

        # Burstiness: max share of posts published within any 3-day window
        ts_days = (g["published_at"].astype("int64") / (1e9 * 86400.0)).to_numpy()
        max_in_3d = 1
        left = 0
        for right in range(len(ts_days)):
            while ts_days[right] - ts_days[left] > 3.0:
                left += 1
            if right - left + 1 > max_in_3d:
                max_in_3d = right - left + 1
        burst_frac = max_in_3d / max(len(ts_days), 1)

        rows.append(
            {
                join_key: cid,
                "follower_tier": tier,
                "post_count": int(len(g)),
                "mean_er": float(g["er"].mean()),
                "like_view_ratio": float(g["like_view_ratio"].mean()),
                "comment_like_ratio": float(g["comment_like_ratio"].mean()),
                "share_like_ratio": float(g["share_like_ratio"].mean()),
                "view_cv": float(view_cv),
                "view_spike_ratio": float(view_spike),
                "low_comment_high_like_rate": float(g["low_comment_high_like"].mean()),
                "max_3d_burst_frac": float(burst_frac),
            }
        )

    feat = pd.DataFrame(rows)

    # Peer-normalized z-scores within follower tier (robust median/IQR fallback to std)
    def _tier_z(series: pd.Series) -> pd.Series:
        med = series.median()
        mad = (series - med).abs().median()
        scale = 1.4826 * mad if mad > 1e-6 else max(float(series.std()), 1e-6)
        return (series - med) / scale

    feat["er_tier_z"] = feat.groupby("follower_tier")["mean_er"].transform(_tier_z)
    feat["comment_ratio_tier_z"] = feat.groupby("follower_tier")["comment_like_ratio"].transform(
        _tier_z
    )
    feat["like_view_tier_z"] = feat.groupby("follower_tier")["like_view_ratio"].transform(_tier_z)
    return feat


def score_creator_anomalies(
    creators_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    *,
    medium_threshold: float = 0.45,
    high_threshold: float = 0.70,
    random_state: int = 42,
) -> pd.DataFrame:
    """Return anomaly_score (0..1), risk_level, and human-readable flags per creator."""
    join_key = "creator_id" if "creator_id" in creators_df.columns else "creator_key"
    feat = build_creator_behavior_features(creators_df, posts_df)

    if len(feat) == 0:
        return pd.DataFrame(columns=[join_key, "anomaly_score", "risk_level", "anomaly_flags"])

    iso_cols = [
        "er_tier_z",
        "like_view_tier_z",
        "comment_ratio_tier_z",
        "view_cv",
        "view_spike_ratio",
        "low_comment_high_like_rate",
        "max_3d_burst_frac",
    ]
    raw_matrix = feat[iso_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy()

    if len(feat) >= 12:
        scaled = RobustScaler().fit_transform(raw_matrix)
        iso = IsolationForest(
            n_estimators=200,
            contamination=0.07,
            random_state=random_state,
        )
        iso.fit(scaled)
        # Higher raw anomaly => lower decision_function; normalize to [0, 1]
        raw_scores = -iso.decision_function(scaled)
        s_min, s_max = float(raw_scores.min()), float(raw_scores.max())
        iso_norm = (raw_scores - s_min) / max(s_max - s_min, 1e-6)
    else:
        iso_norm = np.zeros(len(feat), dtype=float)

    scores: list[float] = []
    risks: list[str] = []
    flags_list: list[list[str]] = []

    for idx, row in feat.iterrows():
        flags: list[str] = []
        rule_risk = 0.0

        if row["post_count"] < 5:
            flags.append("insufficient_post_history")
            rule_risk = max(rule_risk, 0.25)

        if row["er_tier_z"] >= 3.5:
            flags.append("extreme_engagement_rate_vs_tier_peers")
            rule_risk += 0.55
        elif row["er_tier_z"] >= 2.2:
            flags.append("elevated_engagement_rate_vs_tier_peers")
            rule_risk += 0.25

        if row["low_comment_high_like_rate"] >= 0.45 and row["like_view_ratio"] >= 0.10:
            flags.append("inflated_likes_with_near_zero_comments")
            rule_risk += 0.65
        elif row["comment_ratio_tier_z"] <= -2.2 and row["like_view_tier_z"] >= 1.8:
            flags.append("abnormal_like_to_comment_imbalance")
            rule_risk += 0.40

        if row["post_count"] >= 10 and row["view_cv"] < 0.06:
            flags.append("suspiciously_uniform_view_counts")
            rule_risk += 0.70

        if row["max_3d_burst_frac"] >= 0.22 and row["post_count"] >= 10:
            flags.append("abnormal_3day_posting_burst")
            rule_risk += 0.55

        if row["view_spike_ratio"] >= 6.0:
            flags.append("extreme_view_spike_outlier")
            rule_risk += 0.30

        # Blend unsupervised IsolationForest signal with interpretable rule evidence
        blended = float(np.clip(0.35 * float(iso_norm[idx]) + 0.65 * min(rule_risk, 1.0), 0.0, 1.0))
        if rule_risk >= 0.70:
            blended = max(blended, 0.75)

        if blended >= high_threshold:
            risk = RiskLevel.HIGH.value
        elif blended >= medium_threshold:
            risk = RiskLevel.MEDIUM.value
        else:
            risk = RiskLevel.LOW.value

        scores.append(round(blended, 4))
        risks.append(risk)
        flags_list.append(flags)

    return pd.DataFrame(
        {
            join_key: feat[join_key].astype(str),
            "anomaly_score": scores,
            "risk_level": risks,
            "anomaly_flags": flags_list,
        }
    )
