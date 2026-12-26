"""Influencer Intel Agent: runs trained XGBoost + conformal intervals with honest fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.agents.base import AgentEnvelope, BaseAgent, CampaignContext
from app.core.constants import AgentStatus
from app.core.exceptions import ModelUnavailableError
from app.ml.calibration import apply_calibrated_bounds_log_to_count
from app.ml.features import ALL_FEATURE_COLS, build_inference_features
from app.ml.registry import LoadedModelBundle, load_model_bundle


@dataclass(frozen=True)
class CreatorPredictionItem:
    """Single creator prediction record produced by Influencer Intel."""

    creator_id: str
    model_version: str
    prediction_source: str
    predicted_views: float
    predicted_views_low: float
    predicted_views_high: float
    predicted_engagement: float
    predicted_engagement_low: float
    predicted_engagement_high: float
    predicted_engagement_rate: float
    trend_multiplier: float
    feature_snapshot: dict
    is_synthetic: bool


@dataclass(frozen=True)
class InfluencerIntelOutput:
    """Batch prediction payload across candidate creators."""

    model_version: str
    prediction_source: str
    predictions: list[CreatorPredictionItem]


class InfluencerIntelAgent(BaseAgent):
    """Predicts future per-post views and engagement with calibrated lower/upper bounds."""

    name = "influencer_intel"

    def __init__(
        self,
        model_dir: Path,
        configured_version: str = "",
        *,
        preloaded_bundle: LoadedModelBundle | None = None,
    ) -> None:
        self.model_dir = model_dir
        self.configured_version = configured_version
        self._bundle = preloaded_bundle

    def _get_bundle(self) -> LoadedModelBundle:
        if self._bundle is None:
            self._bundle = load_model_bundle(self.model_dir, self.configured_version)
        return self._bundle

    @staticmethod
    def _choose_target_topics(
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        context: CampaignContext,
    ) -> dict[str, str]:
        """Select each creator's most relevant historical topic matching the campaign brief."""
        target_set = {t.lower() for t in context.target_topics}
        preferred: dict[str, str] = {}
        if posts_df.empty:
            return preferred
        for cid, g in posts_df.groupby("creator_id"):
            topics = g["topic"].astype(str)
            matching = topics[topics.str.lower().isin(target_set)]
            if not matching.empty:
                preferred[str(cid)] = str(matching.mode().iloc[0])
            else:
                preferred[str(cid)] = str(topics.mode().iloc[0])
        return preferred

    def run(
        self,
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        context: CampaignContext,
        *,
        topic_multiplier_map: dict[str, float] | None = None,
        allow_baseline_fallback: bool = False,
    ) -> AgentEnvelope[InfluencerIntelOutput]:
        start = time.perf_counter()
        warnings: list[str] = []

        if creators_df.empty:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                errors=["No candidate creators provided to InfluencerIntelAgent."],
                latency_ms=self._elapsed_ms(start),
            )

        preferred_topics = self._choose_target_topics(creators_df, posts_df, context)
        mult_map = topic_multiplier_map or {}
        is_synthetic = bool(creators_df.get("is_synthetic", pd.Series([True])).any())

        try:
            bundle = self._get_bundle()
            feat_df = build_inference_features(
                creators_df,
                posts_df,
                preferred_topics_by_creator=preferred_topics,
            )
            X = bundle.preprocessor.transform(feat_df[ALL_FEATURE_COLS])

            v_mid_log = bundle.views_models["xgb_mid"].predict(X)
            v_low_log = bundle.views_models["xgb_low"].predict(X)
            v_high_log = bundle.views_models["xgb_high"].predict(X)
            v_mid, v_low, v_high = apply_calibrated_bounds_log_to_count(
                v_mid_log, v_low_log, v_high_log, float(bundle.conformal_margins.get("views", 0.0))
            )

            e_mid_log = bundle.engagement_models["xgb_mid"].predict(X)
            e_low_log = bundle.engagement_models["xgb_low"].predict(X)
            e_high_log = bundle.engagement_models["xgb_high"].predict(X)
            e_mid, e_low, e_high = apply_calibrated_bounds_log_to_count(
                e_mid_log,
                e_low_log,
                e_high_log,
                float(bundle.conformal_margins.get("engagement", 0.0)),
            )

            items: list[CreatorPredictionItem] = []
            for idx, row in feat_df.iterrows():
                cid = str(row["creator_id"])
                topic = str(row["topic"])
                t_mult = float(mult_map.get(topic, 1.0))
                pv = round(float(v_mid[idx]), 2)
                pv_low = round(float(v_low[idx]), 2)
                pv_high = round(float(v_high[idx]), 2)
                pe = round(float(e_mid[idx]), 2)
                pe_low = round(float(e_low[idx]), 2)
                pe_high = round(float(e_high[idx]), 2)
                er = round(pe / max(pv, 1.0), 5)

                items.append(
                    CreatorPredictionItem(
                        creator_id=cid,
                        model_version=bundle.version,
                        prediction_source="xgboost_ml",
                        predicted_views=pv,
                        predicted_views_low=pv_low,
                        predicted_views_high=pv_high,
                        predicted_engagement=pe,
                        predicted_engagement_low=pe_low,
                        predicted_engagement_high=pe_high,
                        predicted_engagement_rate=er,
                        trend_multiplier=t_mult,
                        feature_snapshot={
                            "chosen_topic": topic,
                            "content_type": str(row["content_type"]),
                            "creator_prev_post_count": int(row["creator_prev_post_count"]),
                            "follower_tier": str(row["follower_tier"]),
                        },
                        is_synthetic=is_synthetic,
                    )
                )

            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.OK,
                payload=InfluencerIntelOutput(
                    model_version=bundle.version,
                    prediction_source="xgboost_ml",
                    predictions=items,
                ),
                warnings=warnings,
                latency_ms=self._elapsed_ms(start),
            )
        except ModelUnavailableError as exc:
            if not allow_baseline_fallback:
                return AgentEnvelope(
                    agent_name=self.name,
                    status=AgentStatus.FAILED,
                    payload=None,
                    errors=[str(exc)],
                    latency_ms=self._elapsed_ms(start),
                )
            warnings.append(
                f"Trained ML model unavailable ({exc}); using explicit historical_median_fallback."
            )
            return self._run_historical_median_fallback(
                creators_df, posts_df, preferred_topics, mult_map, is_synthetic, warnings, start
            )
        except Exception as exc:
            return AgentEnvelope(
                agent_name=self.name,
                status=AgentStatus.FAILED,
                payload=None,
                errors=[f"InfluencerIntelAgent inference failed: {exc}"],
                latency_ms=self._elapsed_ms(start),
            )

    def _run_historical_median_fallback(
        self,
        creators_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        preferred_topics: dict[str, str],
        mult_map: dict[str, float],
        is_synthetic: bool,
        warnings: list[str],
        start: float,
    ) -> AgentEnvelope[InfluencerIntelOutput]:
        """Transparent non-ML fallback when explicitly opted in via allow_baseline_fallback."""
        posts_by_creator = (
            {str(cid): g for cid, g in posts_df.groupby("creator_id")} if not posts_df.empty else {}
        )
        items: list[CreatorPredictionItem] = []
        for c in creators_df.to_dict(orient="records"):
            cid = str(c["creator_id"])
            g = posts_by_creator.get(cid)
            if g is not None and not g.empty:
                views = g["views"].astype(float)
                eng = (g["likes"] + g["comments"] + g["shares"]).astype(float)
                pv = float(views.median())
                pv_low = float(np.quantile(views, 0.20))
                pv_high = float(np.quantile(views, 0.80))
                pe = float(eng.median())
                pe_low = float(np.quantile(eng, 0.20))
                pe_high = float(np.quantile(eng, 0.80))
                hist_count = int(len(g))
            else:
                followers = float(c["follower_count"])
                pv = max(100.0, followers * 0.20)
                pv_low, pv_high = pv * 0.60, pv * 1.50
                pe = pv * 0.03
                pe_low, pe_high = pe * 0.55, pe * 1.55
                hist_count = 0

            topic = preferred_topics.get(cid, "general")
            pv_low, pv_high = min(pv_low, pv), max(pv_high, pv)
            pe_low, pe_high = min(pe_low, pe), max(pe_high, pe)

            items.append(
                CreatorPredictionItem(
                    creator_id=cid,
                    model_version="historical_median_fallback",
                    prediction_source="historical_median_fallback",
                    predicted_views=round(pv, 2),
                    predicted_views_low=round(pv_low, 2),
                    predicted_views_high=round(pv_high, 2),
                    predicted_engagement=round(pe, 2),
                    predicted_engagement_low=round(pe_low, 2),
                    predicted_engagement_high=round(pe_high, 2),
                    predicted_engagement_rate=round(pe / max(pv, 1.0), 5),
                    trend_multiplier=float(mult_map.get(topic, 1.0)),
                    feature_snapshot={
                        "chosen_topic": topic,
                        "creator_prev_post_count": hist_count,
                        "fallback_reason": "model_unavailable",
                    },
                    is_synthetic=is_synthetic,
                )
            )

        return AgentEnvelope(
            agent_name=self.name,
            status=AgentStatus.DEGRADED,
            payload=InfluencerIntelOutput(
                model_version="historical_median_fallback",
                prediction_source="historical_median_fallback",
                predictions=items,
            ),
            warnings=warnings,
            latency_ms=self._elapsed_ms(start),
        )
