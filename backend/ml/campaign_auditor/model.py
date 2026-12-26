"""Gradient Boosting + IsolationForest blended trust-score model for Campaign Auditor."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.preprocessing import RobustScaler

from ml.campaign_auditor.features import AUDITOR_FEATURE_COLS


@dataclass
class AuditorEnsemble:
    """Blends supervised tampering classifier probability with unsupervised IsolationForest."""

    feature_cols: list[str]
    gb_clf: HistGradientBoostingClassifier
    iso_forest: IsolationForest
    scaler: RobustScaler
    iso_score_min: float
    iso_score_max: float
    gb_weight: float = 0.85

    def predict_components(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xm = X[self.feature_cols].fillna(0.0).to_numpy(dtype=float)
        gb_prob = self.gb_clf.predict_proba(Xm)[:, 1]
        X_scaled = self.scaler.transform(Xm)
        raw_iso = -self.iso_forest.score_samples(X_scaled)  # higher = more anomalous
        denom = max(self.iso_score_max - self.iso_score_min, 1e-6)
        iso_norm = np.clip((raw_iso - self.iso_score_min) / denom, 0.0, 1.0)
        anomaly = np.clip(
            self.gb_weight * gb_prob + (1.0 - self.gb_weight) * iso_norm,
            0.0,
            1.0,
        )
        return gb_prob, iso_norm, anomaly

    def predict_trust_score(self, X: pd.DataFrame) -> np.ndarray:
        _, _, anomaly = self.predict_components(X)
        return np.clip(1.0 - anomaly, 0.0, 1.0)


def fit_auditor_ensemble(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    *,
    gb_weight: float = 0.85,
    seed: int = 2027,
) -> AuditorEnsemble:
    cols = list(AUDITOR_FEATURE_COLS)
    Xm = X_train[cols].fillna(0.0).to_numpy(dtype=float)

    gb_clf = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=250,
        max_depth=5,
        min_samples_leaf=30,
        l2_regularization=2.0,
        random_state=seed,
    )
    gb_clf.fit(Xm, y_train.astype(int))

    # Fit IsolationForest strictly on untampered (normal) creator histories
    scaler = RobustScaler()
    normal_mask = y_train == 0
    X_norm = Xm[normal_mask] if np.any(normal_mask) else Xm
    X_norm_scaled = scaler.fit_transform(X_norm)

    iso_forest = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=seed,
    )
    iso_forest.fit(X_norm_scaled)
    raw_norm = -iso_forest.score_samples(X_norm_scaled)
    s_min = float(np.quantile(raw_norm, 0.05))
    s_max = float(np.quantile(raw_norm, 0.99))

    return AuditorEnsemble(
        feature_cols=cols,
        gb_clf=gb_clf,
        iso_forest=iso_forest,
        scaler=scaler,
        iso_score_min=s_min,
        iso_score_max=s_max,
        gb_weight=float(gb_weight),
    )
