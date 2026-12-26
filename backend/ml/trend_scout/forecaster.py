"""Trend Scout forecasters: Holt-Winters/ETS, Ridge/LightGBM lagged models, and baselines."""

from __future__ import annotations

import warnings
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from statsmodels.tsa.holtwinters import ExponentialSmoothing

GROWTH_SMOOTHING = 5.0
ELIGIBLE_MIN_8W_POSTS = 10


def compute_growth(next_4w: float, last_4w: float) -> float:
    """Official Trend Scout growth formula: (posts_next_4w + 5) / (posts_last_4w + 5)."""
    return float((next_4w + GROWTH_SMOOTHING) / (last_4w + GROWTH_SMOOTHING))


def build_weekly_topic_matrix(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Aggregate post counts into daily/weekly indexed matrix strictly < end_date."""
    if membership_df.empty:
        return pd.DataFrame(columns=topic_ids)
    m = membership_df[membership_df["published_at"] < end_date].copy()
    if m.empty:
        return pd.DataFrame(columns=topic_ids)
    # 7-day bins anchored backward from end_date so bin edges align with evaluation dates
    days_ago = ((end_date - m["published_at"]).dt.total_seconds() / 86400.0).astype(float)
    # Exclude negative just in case
    m = m[days_ago > 0].copy()
    m["week_bucket"] = np.floor((days_ago[days_ago > 0] - 1e-9) / 7.0).astype(int)
    max_bucket = min(int(m["week_bucket"].max()), 156)  # up to 3 years weekly history
    m = m[m["week_bucket"] <= max_bucket]

    pivot = (
        m.groupby(["week_bucket", "topic_id"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=range(max_bucket, -1, -1), columns=topic_ids, fill_value=0)
    )
    # Order chronologically oldest -> newest (row -1 is [end_date - 7d, end_date))
    pivot.index = [end_date - pd.Timedelta(days=7 * (b + 1)) for b in pivot.index]
    return pivot


def window_counts_at_date(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Compute exact 4w/8w/12w historical counts and optional true next-4w counts at `as_of`."""
    m = membership_df
    delta_days = (m["published_at"] - as_of).dt.total_seconds() / 86400.0

    def _cnt(lo: float, hi: float) -> pd.Series:
        sub = m[(delta_days >= lo) & (delta_days < hi)]
        return sub.groupby("topic_id").size().reindex(topic_ids, fill_value=0)

    c_last_4 = _cnt(-28.0, 0.0).astype(float)
    c_prior_4 = _cnt(-56.0, -28.0).astype(float)
    c_last_8 = _cnt(-56.0, 0.0).astype(float)
    c_last_12 = _cnt(-84.0, 0.0).astype(float)
    c_prev_4_8_12 = _cnt(-84.0, -56.0).astype(float)
    c_next_4 = _cnt(0.0, 28.0).astype(float)

    df = pd.DataFrame(
        {
            "topic_id": topic_ids,
            "last_4w": c_last_4.to_numpy(),
            "prior_4w": c_prior_4.to_numpy(),
            "prev_8_12w": c_prev_4_8_12.to_numpy(),
            "last_8w": c_last_8.to_numpy(),
            "last_12w": c_last_12.to_numpy(),
            "next_4w": c_next_4.to_numpy(),
            "eligible": (c_last_8 >= ELIGIBLE_MIN_8W_POSTS).to_numpy(),
            "lag_growth": ((c_last_4 + GROWTH_SMOOTHING) / (c_prior_4 + GROWTH_SMOOTHING)).to_numpy(),
            "momentum": (
                ((c_last_4 + GROWTH_SMOOTHING) / (c_prior_4 + GROWTH_SMOOTHING))
                - ((c_prior_4 + GROWTH_SMOOTHING) / (c_prev_4_8_12 + GROWTH_SMOOTHING))
            ).to_numpy(),
            "share_of_8w_in_last4": ((c_last_4 + 1.0) / (c_last_8 + 2.0)).to_numpy(),
            "true_growth": ((c_next_4 + GROWTH_SMOOTHING) / (c_last_4 + GROWTH_SMOOTHING)).to_numpy(),
            "week_sin": np.sin(2.0 * np.pi * as_of.isocalendar().week / 52.0),
            "week_cos": np.cos(2.0 * np.pi * as_of.isocalendar().week / 52.0),
        }
    )
    return df


LAGGED_FEATURE_COLS: list[str] = [
    "last_4w",
    "prior_4w",
    "prev_8_12w",
    "last_8w",
    "last_12w",
    "lag_growth",
    "momentum",
    "share_of_8w_in_last4",
    "week_sin",
    "week_cos",
]


def predict_holt_winters_ets(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    """Forecast next 4 weekly counts via statsmodels Holt-Winters / ETS strictly < as_of."""
    weekly = build_weekly_topic_matrix(membership_df, topic_ids, as_of)
    stats = window_counts_at_date(membership_df, topic_ids, as_of)
    preds = np.ones(len(topic_ids), dtype=float)

    for i, tid in enumerate(topic_ids):
        if not stats.loc[i, "eligible"]:
            continue
        series = weekly[tid].to_numpy(dtype=float) if tid in weekly.columns else np.zeros(0)
        last_4w = float(stats.loc[i, "last_4w"])
        if len(series) < 8 or float(np.sum(series)) == 0.0:
            preds[i] = compute_growth(last_4w, last_4w)
            continue
        # Use up to latest 52 weeks for responsive ETS fitting
        tail = series[-52:]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    tail,
                    trend="add",
                    damped_trend=True,
                    seasonal=None,
                    initialization_method="estimated",
                ).fit(optimized=True)
                f_4w = float(np.maximum(0.0, model.forecast(4)).sum())
        except Exception:
            f_4w = float(np.mean(tail[-4:]) * 4.0)
        preds[i] = compute_growth(f_4w, last_4w)

    return pd.DataFrame({"topic_id": topic_ids, "pred_growth": preds})


def build_lagged_training_panel(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    cutoff_date: pd.Timestamp,
    *,
    n_weeks_back: int = 104,
) -> pd.DataFrame:
    """Build strictly leak-free panel of snapshots `d` whose full target `d + 28d <= cutoff_date`."""
    frames: list[pd.DataFrame] = []
    latest_safe_anchor = cutoff_date - pd.Timedelta(days=28)
    for w in range(0, n_weeks_back, 2):
        snap_date = latest_safe_anchor - pd.Timedelta(days=7 * w)
        f = window_counts_at_date(membership_df, topic_ids, snap_date)
        f = f[f["eligible"]].copy()
        if not f.empty:
            frames.append(f)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def fit_and_predict_lagged_model(
    model_kind: str,
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    as_of: pd.Timestamp,
    *,
    seed: int = 2027,
) -> tuple[Any, pd.DataFrame]:
    """Train Ridge or LightGBM on strictly past snapshots (`d + 28d <= as_of`) and predict at `as_of`."""
    panel = build_lagged_training_panel(membership_df, topic_ids, as_of)
    cur = window_counts_at_date(membership_df, topic_ids, as_of)
    if panel.empty:
        return None, pd.DataFrame({"topic_id": topic_ids, "pred_growth": cur["lag_growth"].to_numpy()})

    X_tr = panel[LAGGED_FEATURE_COLS].astype(float)
    y_tr = np.log(np.maximum(1e-6, panel["true_growth"].to_numpy(dtype=float)))
    if model_kind == "ridge":
        mdl = Ridge(alpha=10.0)
        mdl.fit(X_tr, y_tr)
    elif model_kind == "lightgbm":
        mdl = lgb.LGBMRegressor(
            n_estimators=180,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=25,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=5.0,
            n_jobs=1,
            force_col_wise=True,
            verbosity=-1,
            random_state=seed,
        )
        mdl.fit(X_tr, y_tr)
    else:
        raise ValueError(f"Unknown model_kind: {model_kind!r}")

    pred_log_g = mdl.predict(cur[LAGGED_FEATURE_COLS].astype(float))
    pred_g = np.exp(np.clip(pred_log_g, -2.5, 2.5))
    return mdl, pd.DataFrame({"topic_id": topic_ids, "pred_growth": pred_g})


def predict_last_month_fastest_baseline(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    as_of: pd.Timestamp,
) -> pd.DataFrame:
    cur = window_counts_at_date(membership_df, topic_ids, as_of)
    return pd.DataFrame({"topic_id": topic_ids, "pred_growth": cur["lag_growth"].to_numpy()})


def score_top_k_hits(
    pred_df: pd.DataFrame,
    truth_df: pd.DataFrame,
    *,
    k: int = 10,
    top_pct: float = 0.20,
) -> dict[str, Any]:
    """Count how many of predicted top-k eligible topics land in true fastest-growing 20%."""
    merged = truth_df[truth_df["eligible"]].merge(pred_df, on="topic_id", how="inner")
    n_elig = len(merged)
    if n_elig == 0:
        return {"eligible_topics": 0, "true_top_20_count": 0, "hits_at_k": 0, "top_k_topics": []}

    top_n_true = max(1, int(np.ceil(n_elig * top_pct)))
    true_top_set = set(
        merged.sort_values(["true_growth", "topic_id"], ascending=[False, True])
        .head(top_n_true)["topic_id"]
        .tolist()
    )
    pred_top_k = (
        merged.sort_values(["pred_growth", "topic_id"], ascending=[False, True])
        .head(min(k, n_elig))["topic_id"]
        .tolist()
    )
    hits = len(set(pred_top_k) & true_top_set)
    return {
        "eligible_topics": int(n_elig),
        "true_top_20_count": int(top_n_true),
        "hits_at_k": int(hits),
        "top_k_topics": pred_top_k,
    }


def simulate_random_top_k(
    truth_df: pd.DataFrame,
    *,
    k: int = 10,
    top_pct: float = 0.20,
    n_sims: int = 1000,
    seed: int = 2027,
) -> float:
    """Monte Carlo random choice hits out of k against true fastest-growing 20% eligible topics."""
    elig = truth_df[truth_df["eligible"]]
    n_elig = len(elig)
    if n_elig == 0:
        return 0.0
    top_n_true = max(1, int(np.ceil(n_elig * top_pct)))
    rng = np.random.default_rng(seed)
    labels = np.zeros(n_elig, dtype=int)
    labels[:top_n_true] = 1
    draw_k = min(k, n_elig)
    hits = [int(labels[rng.choice(n_elig, size=draw_k, replace=False)].sum()) for _ in range(n_sims)]
    return float(np.mean(hits))
