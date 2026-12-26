"""Chronological ML training pipeline: XGBoost (mean + quantile) vs Ridge baseline."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from app.core.logging import get_logger
from app.ml.calibration import (
    apply_calibrated_bounds_log_to_count,
    compute_conformal_margin,
    evaluate_interval_coverage,
)
from app.ml.features import (
    ALL_FEATURE_COLS,
    CATEGORICAL_FEATURE_COLS,
    NUMERIC_FEATURE_COLS,
    build_post_training_features,
)
from app.ml.registry import save_model_bundle
from app.ml.splits import chronological_split

logger = get_logger(__name__)


def _build_preprocessor() -> ColumnTransformer:
    """Create train-only preprocessor handling missing values and unseen categories."""
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUMERIC_FEATURE_COLS),
            ("cat", cat_pipe, CATEGORICAL_FEATURE_COLS),
        ]
    )


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    safe = np.where(denom == 0, 1.0, denom)
    return float(np.mean(2.0 * np.abs(y_pred - y_true) / safe) * 100.0)


def _regression_metrics(
    y_true_log: np.ndarray,
    y_pred_log: np.ndarray,
) -> dict[str, float]:
    y_true = np.expm1(np.clip(y_true_log, -5.0, 20.0))
    y_pred = np.maximum(0.0, np.expm1(np.clip(y_pred_log, -5.0, 20.0)))
    return {
        "log_rmse": round(float(root_mean_squared_error(y_true_log, y_pred_log)), 4),
        "log_mae": round(float(mean_absolute_error(y_true_log, y_pred_log)), 4),
        "log_r2": round(float(r2_score(y_true_log, y_pred_log)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "smape_pct": round(_smape(y_true, y_pred), 2),
    }


def _train_target_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    random_state: int = 42,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Train Ridge baseline + XGBoost mean + XGBoost quantiles (0.10, 0.90)."""
    baseline = Ridge(alpha=5.0)
    baseline.fit(X_train, y_train)
    baseline_val_metrics = _regression_metrics(y_val, baseline.predict(X_val))

    xgb_mid = XGBRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=random_state,
        n_jobs=4,
        early_stopping_rounds=30,
        eval_metric="rmse",
    )
    xgb_mid.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

    xgb_low = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=0.10,
        n_estimators=260,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=random_state + 1,
        n_jobs=4,
    )
    xgb_low.fit(X_train, y_train, verbose=False)

    xgb_high = XGBRegressor(
        objective="reg:quantileerror",
        quantile_alpha=0.90,
        n_estimators=260,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=2.0,
        random_state=random_state + 2,
        n_jobs=4,
    )
    xgb_high.fit(X_train, y_train, verbose=False)

    # Calibrate prediction intervals strictly on the held-out validation split
    val_low = xgb_low.predict(X_val)
    val_high = xgb_high.predict(X_val)
    margin = compute_conformal_margin(y_val, val_low, val_high, alpha=0.20)
    xgb_val_metrics = _regression_metrics(y_val, xgb_mid.predict(X_val))

    models = {
        "baseline_ridge": baseline,
        "xgb_mid": xgb_mid,
        "xgb_low": xgb_low,
        "xgb_high": xgb_high,
    }
    report = {
        "val_baseline_ridge": baseline_val_metrics,
        "val_xgb": xgb_val_metrics,
        "conformal_margin_log": round(margin, 5),
        "best_iteration": int(getattr(xgb_mid, "best_iteration", 0) or 0),
    }
    return models, margin, report


def train_and_save(
    creators_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    model_dir: Path,
    *,
    version: str | None = None,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run full chronological training, evaluation, calibration, and artifact persistence."""
    model_version = version or f"xgb-v1-{datetime.now(UTC).strftime('%Y%m%d%H%M%S')}"
    feat_df = build_post_training_features(posts_df, creators_df)
    split = chronological_split(feat_df)

    # Fit preprocessor strictly on the TRAIN split (zero validation/test leakage)
    preprocessor = _build_preprocessor()
    X_train = preprocessor.fit_transform(split.train[ALL_FEATURE_COLS])
    X_val = preprocessor.transform(split.val[ALL_FEATURE_COLS])
    X_test = preprocessor.transform(split.test[ALL_FEATURE_COLS])

    views_models, views_margin, views_val_report = _train_target_models(
        X_train,
        split.train["log_views"].to_numpy(),
        X_val,
        split.val["log_views"].to_numpy(),
        random_state=random_state,
    )
    eng_models, eng_margin, eng_val_report = _train_target_models(
        X_train,
        split.train["log_engagement"].to_numpy(),
        X_val,
        split.val["log_engagement"].to_numpy(),
        random_state=random_state + 10,
    )

    # Evaluate on the untouched chronological TEST split
    test_metrics: dict[str, Any] = {}
    for label, models, margin, target_col in [
        ("views", views_models, views_margin, "log_views"),
        ("engagement", eng_models, eng_margin, "log_engagement"),
    ]:
        y_test_log = split.test[target_col].to_numpy()
        y_test_raw = np.expm1(y_test_log)
        base_pred_log = models["baseline_ridge"].predict(X_test)
        mid_log = models["xgb_mid"].predict(X_test)
        low_log = models["xgb_low"].predict(X_test)
        high_log = models["xgb_high"].predict(X_test)

        _mid, y_low, y_high = apply_calibrated_bounds_log_to_count(
            mid_log, low_log, high_log, margin
        )
        test_metrics[label] = {
            "baseline_ridge": _regression_metrics(y_test_log, base_pred_log),
            "xgb": _regression_metrics(y_test_log, mid_log),
            "interval_80_nominal": evaluate_interval_coverage(y_test_raw, y_low, y_high),
        }

    is_synthetic = bool(posts_df.get("is_synthetic", pd.Series([True])).any())
    metrics_payload: dict[str, Any] = {
        "model_version": model_version,
        "trained_at": datetime.now(UTC).isoformat(),
        "trained_on_synthetic_data": is_synthetic,
        "split": {
            "strategy": "chronological_8m_2m_2m",
            "train_rows": int(len(split.train)),
            "val_rows": int(len(split.val)),
            "test_rows": int(len(split.test)),
            "train_max_date": split.train["published_at"].max().isoformat(),
            "val_min_date": split.val["published_at"].min().isoformat(),
            "val_max_date": split.val["published_at"].max().isoformat(),
            "test_min_date": split.test["published_at"].min().isoformat(),
            "test_max_date": split.test["published_at"].max().isoformat(),
        },
        "feature_count": int(X_train.shape[1]),
        "numeric_features": NUMERIC_FEATURE_COLS,
        "categorical_features": CATEGORICAL_FEATURE_COLS,
        "validation": {"views": views_val_report, "engagement": eng_val_report},
        "test": test_metrics,
    }

    save_model_bundle(
        model_dir,
        model_version,
        preprocessor=preprocessor,
        views_models=views_models,
        engagement_models=eng_models,
        conformal_margins={"views": views_margin, "engagement": eng_margin},
        metrics=metrics_payload,
    )
    return metrics_payload
