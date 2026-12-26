"""Trend Scout Agent: analyzes historical topic time series and forecasts 4 weeks ahead."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from app.agents.base import AgentEnvelope, BaseAgent, CampaignContext
from app.core.constants import AgentStatus, MomentumLabel


@dataclass(frozen=True)
class WeeklyForecastPoint:
    """One forecasted future week for a social media topic."""

    week_index: int
    week_start: str
    predicted_volume: float
    confidence_low: float
    confidence_high: float
    predicted_engagement_index: float


@dataclass(frozen=True)
class TopicTrendItem:
    """Trend Scout output for one historical topic."""

    topic: str
    trend_score: float
    brief_alignment_score: float
    growth_rate_pct: float
    momentum_label: str
    weekly_forecast: list[WeeklyForecastPoint]
    historical_post_count: int
    confidence_score: float
    is_synthetic: bool


@dataclass(frozen=True)
class TrendScoutOutput:
    """Aggregated Trend Scout payload."""

    topics: list[TopicTrendItem]
    horizon_weeks: int
    topic_multiplier_map: dict[str, float]


def _tokenize(text: str) -> set[str]:
    clean = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    return {tok for tok in clean.split() if len(tok) >= 2}


def _brief_alignment(topic: str, context: CampaignContext) -> float:
    if topic.lower() in {t.lower() for t in context.target_topics}:
        return 1.0
    topic_tokens = _tokenize(topic.replace("_", " "))
    brief_tokens = _tokenize(context.brief_document)
    if not topic_tokens or not brief_tokens:
        return 0.0
    overlap = len(topic_tokens & brief_tokens)
    return round(min(1.0, overlap / max(len(topic_tokens), 1)), 4)


def _forecast_series_ridge_or_ma(
    series: np.ndarray,
    horizon: int,
    *,
    min_history_weeks: int,
) -> tuple[np.ndarray, float, float]:
    """Forecast `horizon` steps ahead using lagged Ridge trend or damped moving average.

    Returns (predictions, residual_std, confidence_score).
    """
    n = len(series)
    if n < min_history_weeks:
        window = series[-min(4, n) :] if n > 0 else np.array([0.0])
        level = float(np.mean(window))
        std = float(np.std(series)) if n > 1 else max(level * 0.35, 1.0)
        return np.full(horizon, max(0.0, level)), std, 0.35

    # Build supervised lag-4 + time-index regression on weekly volume
    lag = 4
    X_rows, y_rows = [], []
    for t in range(lag, n):
        X_rows.append([t, series[t - 1], series[t - 2], series[t - 3], series[t - 4]])
        y_rows.append(series[t])

    if len(X_rows) < 6:
        level = float(np.mean(series[-4:]))
        std = float(np.std(series[-8:])) if n >= 2 else max(level * 0.25, 1.0)
        return np.full(horizon, max(0.0, level)), std, 0.45

    X = np.asarray(X_rows, dtype=float)
    y = np.asarray(y_rows, dtype=float)
    model = Ridge(alpha=10.0)
    model.fit(X, y)
    residuals = y - model.predict(X)
    resid_std = max(float(np.std(residuals)), float(np.mean(series[-8:]) * 0.12), 0.5)

    # Recursive multi-step forecast with mild damping toward recent trend
    history = list(series.astype(float))
    preds: list[float] = []
    last_mean = float(np.mean(series[-8:]))
    cap_high = max(last_mean * 2.5, float(np.max(series)) * 1.4, 5.0)
    for h in range(horizon):
        t_idx = n + h
        x_next = np.array([[t_idx, history[-1], history[-2], history[-3], history[-4]]], dtype=float)
        raw_pred = float(model.predict(x_next)[0])
        damped = 0.80 * raw_pred + 0.20 * history[-1]
        bounded = float(np.clip(damped, 0.0, cap_high))
        preds.append(bounded)
        history.append(bounded)

    # Higher active-week density and tighter relative residual -> higher confidence
    active_ratio = float(np.mean(series > 0))
    rel_err = resid_std / max(float(np.mean(series[-8:])), 1.0)
    conf = float(np.clip(0.45 + 0.35 * active_ratio + 0.20 * max(0.0, 1.0 - rel_err), 0.30, 0.92))
    return np.asarray(preds), resid_std, round(conf, 3)


class TrendScoutAgent(BaseAgent):
    """Analyzes historical topic volume/engagement weekly and forecasts next 4 weeks."""

    name = "trend_scout"

    def __init__(
        self,
        *,
        horizon_weeks: int = 4,
        min_history_weeks: int = 8,
        multiplier_min: float = 0.85,
        multiplier_max: float = 1.25,
    ) -> None:
        self.horizon_weeks = horizon_weeks
        self.min_history_weeks = min_history_weeks
        self.multiplier_min = multiplier_min
        self.multiplier_max = multiplier_max

    def run(self, posts_df: pd.DataFrame, context: CampaignContext) -> AgentEnvelope[TrendScoutOutput]:
        start = time.perf_counter()
        warnings: list[str] = []

        if posts_df.empty:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                payload=None,
                errors=["No historical posts available for trend analysis."],
                latency_ms=self._elapsed_ms(start),
            )

        try:
            df = posts_df.copy()
            df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
            # Align to Monday UTC weekly bins
            df["week_start"] = (
                df["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("W-MON").dt.start_time
            )
            df["views_f"] = df["views"].astype(float).clip(lower=0.0)
            df["eng_total"] = (
                df["likes"].astype(float) + df["comments"].astype(float) + df["shares"].astype(float)
            ).clip(lower=0.0)
            df["er"] = df["eng_total"] / df["views_f"].clip(lower=1.0)

            all_weeks = pd.date_range(
                start=df["week_start"].min(),
                end=df["week_start"].max(),
                freq="7D",
            )
            if len(all_weeks) < self.min_history_weeks:
                warnings.append(
                    f"Only {len(all_weeks)} historical weeks available; forecasts use sparse fallback."
                )

            is_synthetic = bool(df.get("is_synthetic", pd.Series([True])).any())
            base_week = all_weeks.max()

            raw_items: list[dict] = []
            for topic, g in df.groupby("topic"):
                topic_str = str(topic)
                weekly = (
                    g.groupby("week_start")
                    .agg(
                        post_count=("views_f", "count"),
                        total_views=("views_f", "sum"),
                        mean_er=("er", "mean"),
                    )
                    .reindex(all_weeks)
                )
                weekly["post_count"] = weekly["post_count"].fillna(0.0)
                weekly["total_views"] = weekly["total_views"].fillna(0.0)
                # Forward-fill ER on zero-volume weeks then fallback to topic mean
                topic_mean_er = float(g["er"].mean()) if len(g) else 0.03
                weekly["mean_er"] = weekly["mean_er"].ffill().fillna(topic_mean_er)

                # Composite weekly signal = views (captures audience interest & posting volume)
                view_series = weekly["total_views"].to_numpy(dtype=float)
                vol_series = weekly["post_count"].to_numpy(dtype=float)
                preds_views, resid_std, conf = _forecast_series_ridge_or_ma(
                    view_series,
                    self.horizon_weeks,
                    min_history_weeks=self.min_history_weeks,
                )
                preds_vol, _, _ = _forecast_series_ridge_or_ma(
                    vol_series,
                    self.horizon_weeks,
                    min_history_weeks=self.min_history_weeks,
                )

                # Recent vs prior 8-week growth rate (handles zero-baseline cleanly)
                recent_slice = view_series[-min(8, len(view_series)) :]
                prior_slice = (
                    view_series[-min(16, len(view_series)) : -min(8, len(view_series))]
                    if len(view_series) >= 12
                    else view_series[: max(1, len(view_series) // 2)]
                )
                recent_avg = float(np.mean(recent_slice)) if len(recent_slice) else 0.0
                prior_avg = float(np.mean(prior_slice)) if len(prior_slice) else recent_avg
                forecast_avg = float(np.mean(preds_views))

                denom = max(prior_avg, 1.0)
                hist_growth_pct = ((recent_avg - prior_avg) / denom) * 100.0
                proj_growth_pct = ((forecast_avg - max(recent_avg, 1.0)) / max(recent_avg, 1.0)) * 100.0
                blended_growth_pct = float(np.clip(0.55 * hist_growth_pct + 0.45 * proj_growth_pct, -90.0, 250.0))

                # Engagement index relative to overall dataset mean
                global_er = float(df["er"].mean()) if len(df) else 0.03
                eng_index = round(float(np.mean(weekly["mean_er"].tail(4))) / max(global_er, 1e-6), 3)

                weekly_points: list[WeeklyForecastPoint] = []
                for idx in range(self.horizon_weeks):
                    wk_start = (base_week + timedelta(days=7 * (idx + 1))).date().isoformat()
                    spread = 1.28 * resid_std * math.sqrt(1.0 + 0.25 * idx)
                    pred_v = round(float(preds_vol[idx]), 2)
                    low_v = round(max(0.0, pred_v - (spread / max(float(np.mean(view_series) / max(float(np.mean(vol_series)), 1.0)), 1.0))), 2)
                    high_v = round(pred_v + (spread / max(float(np.mean(view_series) / max(float(np.mean(vol_series)), 1.0)), 1.0)), 2)
                    # Ensure ordered bounds even when view/vol ratio collapses
                    low_v = min(low_v, pred_v)
                    high_v = max(high_v, pred_v)
                    weekly_points.append(
                        WeeklyForecastPoint(
                            week_index=idx + 1,
                            week_start=wk_start,
                            predicted_volume=pred_v,
                            confidence_low=low_v,
                            confidence_high=high_v,
                            predicted_engagement_index=eng_index,
                        )
                    )

                alignment = _brief_alignment(topic_str, context)
                raw_items.append(
                    {
                        "topic": topic_str,
                        "blended_growth_pct": blended_growth_pct,
                        "eng_index": eng_index,
                        "recent_avg_views": recent_avg,
                        "alignment": alignment,
                        "weekly_points": weekly_points,
                        "historical_post_count": int(len(g)),
                        "confidence_score": conf,
                    }
                )

            # Normalize trend_score to 0..100 across topics using growth + engagement index
            growths = np.array([r["blended_growth_pct"] for r in raw_items], dtype=float)
            engs = np.array([r["eng_index"] for r in raw_items], dtype=float)
            g_min, g_max = float(growths.min()), float(growths.max())
            e_min, e_max = float(engs.min()), float(engs.max())

            topics_out: list[TopicTrendItem] = []
            mult_map: dict[str, float] = {}
            for r in raw_items:
                g_norm = (r["blended_growth_pct"] - g_min) / max(g_max - g_min, 1e-6)
                e_norm = (r["eng_index"] - e_min) / max(e_max - e_min, 1e-6)
                score = round(float(np.clip((0.75 * g_norm + 0.25 * e_norm) * 100.0, 0.0, 100.0)), 2)

                gp = r["blended_growth_pct"]
                if gp >= 35.0:
                    label = MomentumLabel.EMERGING.value
                elif gp >= 10.0:
                    label = MomentumLabel.RISING.value
                elif gp >= -10.0:
                    label = MomentumLabel.STABLE.value
                else:
                    label = MomentumLabel.DECLINING.value

                # Trend multiplier bounded cleanly in [multiplier_min, multiplier_max]
                mult = self.multiplier_min + (score / 100.0) * (self.multiplier_max - self.multiplier_min)
                mult = round(float(np.clip(mult, self.multiplier_min, self.multiplier_max)), 4)
                mult_map[r["topic"]] = mult

                topics_out.append(
                    TopicTrendItem(
                        topic=r["topic"],
                        trend_score=score,
                        brief_alignment_score=r["alignment"],
                        growth_rate_pct=round(gp, 2),
                        momentum_label=label,
                        weekly_forecast=r["weekly_points"],
                        historical_post_count=r["historical_post_count"],
                        confidence_score=r["confidence_score"],
                        is_synthetic=is_synthetic,
                    )
                )

            topics_out.sort(key=lambda item: (item.brief_alignment_score, item.trend_score), reverse=True)
            status = AgentStatus.DEGRADED if warnings else AgentStatus.OK
            return AgentEnvelope(
                agent_name=self.name,
                status=status,
                payload=TrendScoutOutput(
                    topics=topics_out,
                    horizon_weeks=self.horizon_weeks,
                    topic_multiplier_map=mult_map,
                ),
                warnings=warnings,
                latency_ms=self._elapsed_ms(start),
            )
        except Exception as exc:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                payload=None,
                errors=[f"TrendScoutAgent failed: {exc}"],
                latency_ms=self._elapsed_ms(start),
            )
