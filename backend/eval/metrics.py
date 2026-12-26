"""Offline evaluation metrics: MAE, 80% interval coverage/width, and creator-cluster bootstrap CIs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error ignoring pairs where either entry is NaN."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(yt[mask] - yp[mask])))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error ignoring pairs where either entry is NaN."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    return float(np.sqrt(np.mean((yt[mask] - yp[mask]) ** 2)))


def interval_coverage(
    y_true: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
) -> float:
    """Empirical interval coverage fraction in [0.0, 1.0]."""
    yt = np.asarray(y_true, dtype=float)
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return float("nan")
    return float(np.mean((yt[mask] >= lo[mask]) & (yt[mask] <= hi[mask])))


def interval_width(low: np.ndarray, high: np.ndarray) -> dict[str, float]:
    """Mean and median interval width (high - low)."""
    lo = np.asarray(low, dtype=float)
    hi = np.asarray(high, dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    if not np.any(mask):
        return {"mean_width": float("nan"), "median_width": float("nan")}
    widths = hi[mask] - lo[mask]
    return {
        "mean_width": float(np.mean(widths)),
        "median_width": float(np.median(widths)),
    }


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, quantile: float) -> float:
    """Pinball (quantile) loss for a given quantile level in (0, 1)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(yt) & np.isfinite(yp)
    if not np.any(mask):
        return float("nan")
    diff = yt[mask] - yp[mask]
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def check_range_requirement(
    coverage: float,
    mean_width: float,
    *,
    baseline_mean_width: float | None = None,
    min_cov: float = 0.75,
    max_cov: float = 0.85,
) -> dict[str, bool | float | None]:
    """Check official 80% range criteria: 75–85% coverage and narrower than p10-p90 baseline."""
    cov_ok = bool(np.isfinite(coverage) and min_cov <= coverage <= max_cov)
    narrower_ok: bool | None = None
    if baseline_mean_width is not None and np.isfinite(baseline_mean_width):
        narrower_ok = bool(mean_width < baseline_mean_width)
    return {
        "coverage": round(coverage, 5),
        "coverage_in_75_85_pct": cov_ok,
        "mean_width": round(mean_width, 5),
        "baseline_mean_width": (
            round(baseline_mean_width, 5) if baseline_mean_width is not None else None
        ),
        "narrower_than_baseline": narrower_ok,
    }


@dataclass(frozen=True)
class BootstrapCI:
    """Cluster bootstrap confidence interval resampled over creators."""

    point_estimate: float
    ci_low: float
    ci_high: float
    n_creators: int
    n_resamples: int
    ci_level: float

    def to_dict(self) -> dict[str, float | int]:
        return {
            "point_estimate": round(self.point_estimate, 5),
            "ci_low": round(self.ci_low, 5),
            "ci_high": round(self.ci_high, 5),
            "n_creators": self.n_creators,
            "n_resamples": self.n_resamples,
            "ci_level": self.ci_level,
        }


def bootstrap_creator_ci(
    df: pd.DataFrame,
    metric_fn: Callable[[pd.DataFrame], float],
    *,
    creator_col: str = "channel_id",
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI:
    """Cluster bootstrap CI resampling unique creators with replacement (default 1000 resamples)."""
    if df.empty:
        raise ValueError("Cannot compute bootstrap CI on an empty DataFrame.")

    point = float(metric_fn(df))
    groups = [g for _, g in df.groupby(creator_col, sort=True)]
    n_creators = len(groups)
    rng = np.random.default_rng(seed)

    boot_vals = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sampled_idxs = rng.integers(0, n_creators, size=n_creators)
        sampled_df = pd.concat([groups[i] for i in sampled_idxs], ignore_index=True)
        boot_vals[b] = float(metric_fn(sampled_df))

    alpha = 1.0 - ci_level
    ci_low = float(np.nanquantile(boot_vals, alpha / 2.0))
    ci_high = float(np.nanquantile(boot_vals, 1.0 - alpha / 2.0))
    return BootstrapCI(
        point_estimate=point,
        ci_low=ci_low,
        ci_high=ci_high,
        n_creators=n_creators,
        n_resamples=n_resamples,
        ci_level=ci_level,
    )


def bootstrap_creator_diff_ci(
    df: pd.DataFrame,
    metric_fn_a: Callable[[pd.DataFrame], float],
    metric_fn_b: Callable[[pd.DataFrame], float],
    *,
    creator_col: str = "channel_id",
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI:
    """Paired cluster bootstrap CI for metric_a - metric_b over creators."""
    return bootstrap_creator_ci(
        df,
        lambda sub: float(metric_fn_a(sub)) - float(metric_fn_b(sub)),
        creator_col=creator_col,
        n_resamples=n_resamples,
        ci_level=ci_level,
        seed=seed,
    )
