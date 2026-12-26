"""LightGBM quantile regression (p10/p50/p90) + Split-Conformal (CQR) calibration."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


def compute_age_sample_weights(
    published_at: pd.Series,
    reference_date: pd.Timestamp,
    *,
    enabled: bool = False,
    cutoff_years: float = 3.0,
    half_life_years: float = 2.0,
    min_weight: float = 0.25,
) -> np.ndarray:
    """Down-weight posts older than ~3 years via smooth exponential decay."""
    if not enabled:
        return np.ones(len(published_at), dtype=float)
    pub = pd.to_datetime(published_at, utc=True)
    age_years = np.maximum(0.0, (reference_date - pub).dt.total_seconds().to_numpy() / (365.25 * 86400.0))
    excess = np.maximum(0.0, age_years - cutoff_years)
    weights = np.power(0.5, excess / half_life_years)
    return np.clip(weights, min_weight, 1.0)


def cqr_nonconformity_qhat(
    y_true: np.ndarray,
    pred_low: np.ndarray,
    pred_high: np.ndarray,
    *,
    alpha: float = 0.20,
) -> float:
    """Finite-sample Conformalized Quantile Regression offset for nominal 1-alpha coverage."""
    n = len(y_true)
    if n == 0:
        return 0.0
    scores = np.maximum(pred_low - y_true, y_true - pred_high)
    level = min(1.0, max(0.0, math.ceil((n + 1) * (1.0 - alpha)) / n))
    return float(np.quantile(scores, level))


def apply_cqr_bounds(
    low: np.ndarray,
    mid: np.ndarray,
    high: np.ndarray,
    q_hat: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift lower/upper quantiles symmetrically by CQR q_hat and enforce low <= mid <= high."""
    c_low = np.minimum(low - q_hat, mid)
    c_high = np.maximum(high + q_hat, mid)
    return c_low, mid, c_high


def cross_conformal_tuning_bounds(
    creator_ids: np.ndarray,
    y_true: np.ndarray,
    low: np.ndarray,
    mid: np.ndarray,
    high: np.ndarray,
    *,
    n_splits: int = 5,
    alpha: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Honest out-of-fold creator-grouped CQR bounds on tuning + full-tuning q_hat for final test."""
    n_creators = len(np.unique(creator_ids))
    k = min(n_splits, n_creators)
    if k < 2:
        q_full = cqr_nonconformity_qhat(y_true, low, high, alpha=alpha)
        cl, cm, ch = apply_cqr_bounds(low, mid, high, q_full)
        return cl, cm, ch, q_full

    oof_low = np.empty_like(low)
    oof_high = np.empty_like(high)
    gkf = GroupKFold(n_splits=k)
    for cal_idx, eval_idx in gkf.split(low, y_true, groups=creator_ids):
        q_fold = cqr_nonconformity_qhat(y_true[cal_idx], low[cal_idx], high[cal_idx], alpha=alpha)
        cl, _, ch = apply_cqr_bounds(low[eval_idx], mid[eval_idx], high[eval_idx], q_fold)
        oof_low[eval_idx] = cl
        oof_high[eval_idx] = ch

    full_qhat = cqr_nonconformity_qhat(y_true, low, high, alpha=alpha)
    return oof_low, mid, oof_high, full_qhat


def target_to_views(y_log_ratio: float | np.ndarray, usual_views: float | np.ndarray):
    """Display conversion: views_pred = (usual + 1) * exp(y_pred) - 1, clamped >= 0."""
    return np.maximum(0.0, (np.asarray(usual_views, dtype=float) + 1.0) * np.exp(np.clip(y_log_ratio, -10.0, 12.0)) - 1.0)


@dataclass
class QuantileLGBMModel:
    """Wrapper holding p10, p50, p90 LightGBM regressors and calibrated CQR offset."""

    params: dict[str, Any]
    feature_cols: list[str]
    model_q10: lgb.LGBMRegressor | None = None
    model_q50: lgb.LGBMRegressor | None = None
    model_q90: lgb.LGBMRegressor | None = None
    q_hat: float = 0.0

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        *,
        sample_weight: np.ndarray | None = None,
        seed: int = 2027,
    ) -> QuantileLGBMModel:
        base_kwargs = {
            "objective": "quantile",
            "n_jobs": 1,
            "force_col_wise": True,
            "verbosity": -1,
            "random_state": seed,
            **self.params,
        }
        self.model_q10 = lgb.LGBMRegressor(alpha=0.10, **base_kwargs)
        self.model_q50 = lgb.LGBMRegressor(alpha=0.50, **base_kwargs)
        self.model_q90 = lgb.LGBMRegressor(alpha=0.90, **base_kwargs)

        self.model_q10.fit(X_train[self.feature_cols], y_train, sample_weight=sample_weight)
        self.model_q50.fit(X_train[self.feature_cols], y_train, sample_weight=sample_weight)
        self.model_q90.fit(X_train[self.feature_cols], y_train, sample_weight=sample_weight)
        return self

    def predict_raw(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.model_q10 is None or self.model_q50 is None or self.model_q90 is None:
            raise RuntimeError("QuantileLGBMModel is not fitted.")
        Xm = X[self.feature_cols]
        p10 = self.model_q10.predict(Xm)
        p50 = self.model_q50.predict(Xm)
        p90 = self.model_q90.predict(Xm)
        # Prevent quantile crossing
        low = np.minimum(p10, p50)
        high = np.maximum(p90, p50)
        return low, p50, high

    def predict_calibrated(
        self,
        X: pd.DataFrame,
        *,
        q_hat_override: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        low, mid, high = self.predict_raw(X)
        q = self.q_hat if q_hat_override is None else q_hat_override
        return apply_cqr_bounds(low, mid, high, q)


# 16 compact, principled tuning trials (<= 20 trials limit!) comparing unweighted vs >3yr time decay.
TUNING_TRIALS: list[dict[str, Any]] = [
    {"trial": 1, "age_weight": False, "n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0},
    {"trial": 2, "age_weight": False, "n_estimators": 350, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.80, "reg_lambda": 5.0},
    {"trial": 3, "age_weight": False, "n_estimators": 300, "learning_rate": 0.025, "num_leaves": 15, "min_child_samples": 80, "subsample": 0.80, "colsample_bytree": 0.75, "reg_lambda": 10.0},
    {"trial": 4, "age_weight": False, "n_estimators": 400, "learning_rate": 0.02, "num_leaves": 23, "min_child_samples": 60, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 8.0},
    {"trial": 5, "age_weight": True, "n_estimators": 250, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0},
    {"trial": 6, "age_weight": True, "n_estimators": 350, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 40, "subsample": 0.85, "colsample_bytree": 0.80, "reg_lambda": 5.0},
    {"trial": 7, "age_weight": True, "n_estimators": 300, "learning_rate": 0.025, "num_leaves": 15, "min_child_samples": 80, "subsample": 0.80, "colsample_bytree": 0.75, "reg_lambda": 10.0},
    {"trial": 8, "age_weight": True, "n_estimators": 400, "learning_rate": 0.02, "num_leaves": 23, "min_child_samples": 60, "subsample": 0.80, "colsample_bytree": 0.70, "reg_lambda": 8.0},
    {"trial": 9, "age_weight": False, "n_estimators": 200, "learning_rate": 0.04, "num_leaves": 12, "min_child_samples": 100, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 12.0},
    {"trial": 10, "age_weight": True, "n_estimators": 200, "learning_rate": 0.04, "num_leaves": 12, "min_child_samples": 100, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 12.0},
    {"trial": 11, "age_weight": True, "n_estimators": 500, "learning_rate": 0.015, "num_leaves": 15, "min_child_samples": 60, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 6.0},
    {"trial": 12, "age_weight": False, "n_estimators": 500, "learning_rate": 0.015, "num_leaves": 15, "min_child_samples": 60, "subsample": 0.85, "colsample_bytree": 0.75, "reg_lambda": 6.0},
    {"trial": 13, "age_weight": True, "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 9, "min_child_samples": 50, "subsample": 0.90, "colsample_bytree": 0.80, "reg_lambda": 15.0},
    {"trial": 14, "age_weight": False, "n_estimators": 300, "learning_rate": 0.03, "num_leaves": 9, "min_child_samples": 50, "subsample": 0.90, "colsample_bytree": 0.80, "reg_lambda": 15.0},
    {"trial": 15, "age_weight": True, "n_estimators": 350, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.75, "colsample_bytree": 0.70, "reg_lambda": 10.0},
    {"trial": 16, "age_weight": False, "n_estimators": 350, "learning_rate": 0.02, "num_leaves": 31, "min_child_samples": 100, "subsample": 0.75, "colsample_bytree": 0.70, "reg_lambda": 10.0},
]
