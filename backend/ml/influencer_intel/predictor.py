"""Public inference wrapper exposing predict(creator_id, as_of_date, mode, caption, brief)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

from ml.influencer_intel.features import (
    BriefFitEncoder,
    CaptionTextEncoder,
    assemble_model_matrix,
    build_base_feature_frame,
)
from ml.influencer_intel.model import QuantileLGBMModel, target_to_views

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_DIR = BACKEND_ROOT / "trained_models" / "influencer_intel"
DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"


class InfluencerIntelPredictor:
    """Loads saved POST and PLAN LightGBM+CQR bundles and serves leak-free predictions."""

    def __init__(
        self,
        artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
        data_parquet: Path = DEFAULT_PARQUET,
        *,
        history_df: pd.DataFrame | None = None,
    ) -> None:
        self.artifact_dir = Path(artifact_dir)
        self.data_parquet = Path(data_parquet)
        self.post_bundle = joblib.load(self.artifact_dir / "post_bundle.joblib")
        self.plan_bundle = joblib.load(self.artifact_dir / "plan_bundle.joblib")
        self._history_df = history_df

    def _get_history(self) -> pd.DataFrame:
        if self._history_df is None:
            df = pd.read_parquet(self.data_parquet)
            df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
            self._history_df = df
        return self._history_df

    def predict(
        self,
        creator_id: str,
        as_of_date: str | pd.Timestamp,
        mode: Literal["post", "plan"] = "plan",
        caption: str | None = None,
        brief: str | None = None,
        *,
        duration_seconds: float | None = None,
    ) -> dict:
        if mode not in ("post", "plan"):
            raise ValueError(f"mode must be 'post' or 'plan', got {mode!r}.")

        pred_ts = pd.to_datetime(as_of_date, utc=True)
        hist = self._get_history()
        # Keep ONLY rows strictly earlier than prediction date for this creator
        creator_hist = hist[
            (hist["channel_id"].astype(str) == str(creator_id))
            & (pd.to_datetime(hist["published_at"], utc=True) < pred_ts)
        ].copy()

        # Append synthetic query row strictly for feature extraction (never reads its views!)
        query_row = {
            "channel_id": str(creator_id),
            "video_id": "__query__",
            "published_at": pred_ts,
            "title": str(caption or "") if mode == "post" else "",
            "hashtags": [],
            "duration_seconds": (
                float(duration_seconds)
                if duration_seconds is not None
                else np.nan
            ),
            "views": 0.0,
        }
        combined = pd.concat([creator_hist, pd.DataFrame([query_row])], ignore_index=True)
        base_df = build_base_feature_frame(combined)
        q_df = base_df[base_df["video_id"] == "__query__"].reset_index(drop=True)

        bundle = self.post_bundle if mode == "post" else self.plan_bundle
        model: QuantileLGBMModel = bundle["model"]
        cap_enc: CaptionTextEncoder | None = bundle.get("caption_encoder")
        brief_enc: BriefFitEncoder | None = bundle.get("brief_encoder")

        X, feat_cols = assemble_model_matrix(
            q_df,
            mode=mode,
            caption_encoder=cap_enc,
            brief_encoder=brief_enc,
            brief_texts=[str(brief or "")] if mode == "plan" else None,
            fit_encoders=False,
        )
        low_y, mid_y, high_y = model.predict_calibrated(X)
        usual = float(q_df["usual_views"].iloc[0]) if np.isfinite(q_df["usual_views"].iloc[0]) else None

        if usual is not None:
            low_v = float(target_to_views(low_y[0], usual))
            mid_v = float(target_to_views(mid_y[0], usual))
            high_v = float(target_to_views(high_y[0], usual))
        else:
            low_v = mid_v = high_v = None

        features_used = {
            col: (None if pd.isna(X[col].iloc[0]) else round(float(X[col].iloc[0]), 6))
            for col in feat_cols
        }
        return {
            "creator_id": str(creator_id),
            "as_of_date": pred_ts.isoformat(),
            "mode": mode,
            "model_version": bundle["model_version"],
            "prior_allowed_count": int(q_df["raw_prior_allowed_count"].iloc[0]),
            "usual_result": round(usual, 2) if usual is not None else None,
            "low": round(float(low_y[0]), 5),
            "mid": round(float(mid_y[0]), 5),
            "high": round(float(high_y[0]), 5),
            "low_views": round(low_v, 2) if low_v is not None else None,
            "mid_views": round(mid_v, 2) if mid_v is not None else None,
            "high_views": round(high_v, 2) if high_v is not None else None,
            "features_used": features_used,
        }


_DEFAULT_PREDICTOR: InfluencerIntelPredictor | None = None


def predict(
    creator_id: str,
    as_of_date: str | pd.Timestamp,
    mode: Literal["post", "plan"] = "plan",
    caption: str | None = None,
    brief: str | None = None,
    *,
    duration_seconds: float | None = None,
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    data_parquet: Path = DEFAULT_PARQUET,
) -> dict:
    """Module-level convenience wrapper matching the required Influencer Intel contract."""
    global _DEFAULT_PREDICTOR
    if (
        _DEFAULT_PREDICTOR is None
        or _DEFAULT_PREDICTOR.artifact_dir != Path(artifact_dir)
        or _DEFAULT_PREDICTOR.data_parquet != Path(data_parquet)
    ):
        _DEFAULT_PREDICTOR = InfluencerIntelPredictor(
            artifact_dir=artifact_dir, data_parquet=data_parquet
        )
    return _DEFAULT_PREDICTOR.predict(
        creator_id=creator_id,
        as_of_date=as_of_date,
        mode=mode,
        caption=caption,
        brief=brief,
        duration_seconds=duration_seconds,
    )
