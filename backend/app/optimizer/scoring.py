"""Utility scoring function blending ML predictions, trend alignment, relevance, and risk."""

from __future__ import annotations

import numpy as np

from app.core.constants import CampaignObjective, RiskMode
from app.optimizer.models import OptimizerCandidate, OptimizerConfig


def _pick_risk_adjusted_metric(
    low: float,
    mid: float,
    high: float,
    risk_mode: str,
) -> float:
    if risk_mode == RiskMode.CONSERVATIVE.value:
        return max(0.0, low)
    if risk_mode == RiskMode.AGGRESSIVE.value:
        return max(0.0, 0.70 * mid + 0.30 * high)
    return max(0.0, mid)


def compute_candidate_utilities(
    candidates: list[OptimizerCandidate],
    config: OptimizerConfig,
) -> dict[str, float]:
    """Compute positive per-post composite utility scores for all eligible candidates."""
    if not candidates:
        return {}

    views_vals = np.array(
        [
            _pick_risk_adjusted_metric(
                c.predicted_views_low,
                c.predicted_views,
                c.predicted_views_high,
                config.risk_mode,
            )
            for c in candidates
        ],
        dtype=float,
    )
    eng_vals = np.array(
        [
            _pick_risk_adjusted_metric(
                c.predicted_engagement_low,
                c.predicted_engagement,
                c.predicted_engagement_high,
                config.risk_mode,
            )
            for c in candidates
        ],
        dtype=float,
    )

    # Normalize onto comparable scales using positive 95th-percentile denominators
    v_scale = max(float(np.quantile(views_vals, 0.95)), 1.0)
    e_scale = max(float(np.quantile(eng_vals, 0.95)), 1.0)
    v_norm = views_vals / v_scale
    e_norm = eng_vals / e_scale

    if config.objective == CampaignObjective.MAXIMIZE_VIEWS.value:
        base = 0.85 * v_norm + 0.15 * e_norm
    elif config.objective == CampaignObjective.MAXIMIZE_ENGAGEMENT.value:
        base = 0.15 * v_norm + 0.85 * e_norm
    else:
        base = 0.40 * v_norm + 0.60 * e_norm

    utilities: dict[str, float] = {}
    for idx, c in enumerate(candidates):
        # Relevance acts as a gentle floor + strong priority boost (keeps relevant creators ahead)
        rel_factor = 0.25 + 0.75 * float(np.clip(c.relevance_score, 0.0, 1.0))
        # Anomaly penalty reduces effective utility when strict filtering is disabled
        risk_penalty = max(0.05, 1.0 - config.anomaly_penalty_weight * float(np.clip(c.anomaly_score, 0.0, 1.0)))
        trend_factor = max(0.5, float(c.effective_trend_multiplier))

        score = float(base[idx] * rel_factor * risk_penalty * trend_factor * 100.0)
        utilities[c.creator_id] = round(max(0.01, score), 4)

    return utilities
