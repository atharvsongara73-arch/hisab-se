"""Split conformal prediction calibration for well-calibrated lower/upper bounds."""

from __future__ import annotations

import math

import numpy as np


def compute_conformal_margin(
    y_true_log: np.ndarray,
    pred_low_log: np.ndarray,
    pred_high_log: np.ndarray,
    *,
    alpha: float = 0.20,
) -> float:
    """Compute finite-sample conformal adjustment margin in log1p space (80% default coverage)."""
    if len(y_true_log) == 0:
        return 0.0
    scores = np.maximum(pred_low_log - y_true_log, y_true_log - pred_high_log)
    n = len(scores)
    q_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
    return float(np.quantile(scores, q_level))


def apply_calibrated_bounds_log_to_count(
    pred_mid_log: np.ndarray,
    pred_low_log: np.ndarray,
    pred_high_log: np.ndarray,
    margin_log: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply conformal margin in log space, invert with expm1, and enforce ordering."""
    adj_low_log = np.minimum(pred_low_log - margin_log, pred_mid_log)
    adj_high_log = np.maximum(pred_high_log + margin_log, pred_mid_log)

    mid = np.maximum(0.0, np.expm1(np.clip(pred_mid_log, -5.0, 20.0)))
    low = np.maximum(0.0, np.expm1(np.clip(adj_low_log, -5.0, 20.0)))
    high = np.maximum(mid, np.expm1(np.clip(adj_high_log, -5.0, 20.0)))
    low = np.minimum(low, mid)
    return mid, low, high


def evaluate_interval_coverage(
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_high: np.ndarray,
) -> dict[str, float]:
    """Report empirical coverage fraction and mean interval width."""
    covered = (y_true >= y_low) & (y_true <= y_high)
    widths = y_high - y_low
    return {
        "coverage_pct": round(float(np.mean(covered) * 100.0), 2),
        "mean_width": round(float(np.mean(widths)), 2),
        "median_width": round(float(np.median(widths)), 2),
    }
