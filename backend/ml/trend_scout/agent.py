"""Public Trend Scout interface: forecast(as_of_date, k=10) and topic_match(brief_text)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.trend_scout.forecaster import (
    LAGGED_FEATURE_COLS,
    predict_holt_winters_ets,
    predict_last_month_fastest_baseline,
    window_counts_at_date,
)
from ml.trend_scout.topics import build_post_topic_membership, load_topics

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT_PATH = BACKEND_ROOT / "trained_models" / "trend_scout" / "trend_scout_bundle.joblib"
DEFAULT_TOPICS_PATH = BACKEND_ROOT / "data" / "topics.json"
DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"


class TrendScout:
    """Loads frozen seen-creator topics & winning forecaster selected on tuning dates."""

    def __init__(
        self,
        artifact_path: Path = DEFAULT_ARTIFACT_PATH,
        topics_path: Path = DEFAULT_TOPICS_PATH,
        data_parquet: Path = DEFAULT_PARQUET,
        *,
        seen_membership_df: pd.DataFrame | None = None,
    ) -> None:
        self.bundle = joblib.load(artifact_path)
        self.topics = load_topics(topics_path)
        self.topic_by_id = {t["topic_id"]: t for t in self.topics}
        self.topic_ids = [t["topic_id"] for t in self.topics]
        self.data_parquet = Path(data_parquet)
        self._membership_df = seen_membership_df

    def _get_membership(self) -> pd.DataFrame:
        if self._membership_df is None:
            raw = pd.read_parquet(self.data_parquet)
            unseen = set(self.bundle.get("unseen_creator_ids", []))
            seen_df = raw[~raw["channel_id"].astype(str).isin(unseen)].copy()
            self._membership_df = build_post_topic_membership(seen_df, self.topics)
        return self._membership_df

    def forecast(self, as_of_date: str | pd.Timestamp, k: int = 10) -> list[dict]:
        as_of = pd.to_datetime(as_of_date, utc=True)
        mem = self._get_membership()
        # Strictly filter to history before as_of (zero future leakage)
        past_mem = mem[mem["published_at"] < as_of].copy()
        cur = window_counts_at_date(past_mem, self.topic_ids, as_of)
        elig_cur = cur[cur["eligible"]].copy()
        if elig_cur.empty:
            return []

        method = self.bundle["best_method"]
        if method in ("ridge", "lightgbm") and self.bundle.get("model") is not None:
            preds = np.exp(
                np.clip(self.bundle["model"].predict(cur[LAGGED_FEATURE_COLS].astype(float)), -2.5, 2.5)
            )
            pred_df = pd.DataFrame({"topic_id": self.topic_ids, "pred_growth": preds})
        elif method == "holt_winters_ets":
            pred_df = predict_holt_winters_ets(past_mem, self.topic_ids, as_of)
        else:
            pred_df = predict_last_month_fastest_baseline(past_mem, self.topic_ids, as_of)

        merged = elig_cur.merge(pred_df, on="topic_id", how="left")
        merged = merged.sort_values(["pred_growth", "topic_id"], ascending=[False, True]).reset_index(drop=True)
        g_min, g_max = float(merged["pred_growth"].min()), float(merged["pred_growth"].max())

        results: list[dict] = []
        for row in merged.head(k).to_dict(orient="records"):
            tid = row["topic_id"]
            pg = float(row["pred_growth"])
            score = 100.0 * (pg - g_min) / max(g_max - g_min, 1e-6) if len(merged) > 1 else 50.0
            conf = float(np.clip(0.35 + 0.55 * min(1.0, float(row["last_8w"]) / 60.0), 0.35, 0.92))
            results.append(
                {
                    "topic_id": tid,
                    "label": self.topic_by_id[tid]["label"],
                    "predicted_growth": round(pg, 4),
                    "score": round(score, 2),
                    "confidence": round(conf, 3),
                    "posts_last_8w": int(row["last_8w"]),
                    "posts_last_4w": int(row["last_4w"]),
                    "method": method,
                    "only_seen_creators": True,
                }
            )
        return results

    def topic_match(self, brief_text: str, *, top_k: int = 10) -> list[dict]:
        """Match campaign brief text against frozen topics using TF-IDF + lexical overlap."""
        if not brief_text or not brief_text.strip() or not self.topics:
            return []
        docs = [t["label"] for t in self.topics]
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english")
        mat = vec.fit_transform([brief_text.lower(), *docs])
        sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
        brief_low = brief_text.lower()

        scored = []
        for idx, t in enumerate(self.topics):
            exact = 0.5 if t["label"].lower() in brief_low else 0.0
            total = float(np.clip(sims[idx] + exact, 0.0, 1.0))
            if total > 0.0:
                scored.append(
                    {
                        "topic_id": t["topic_id"],
                        "label": t["label"],
                        "match_score": round(total, 4),
                    }
                )
        scored.sort(key=lambda r: r["match_score"], reverse=True)
        return scored[:top_k]


_DEFAULT_SCOUT: TrendScout | None = None


def forecast(as_of_date: str | pd.Timestamp, k: int = 10) -> list[dict]:
    global _DEFAULT_SCOUT
    if _DEFAULT_SCOUT is None:
        _DEFAULT_SCOUT = TrendScout()
    return _DEFAULT_SCOUT.forecast(as_of_date=as_of_date, k=k)


def topic_match(brief_text: str, *, top_k: int = 10) -> list[dict]:
    global _DEFAULT_SCOUT
    if _DEFAULT_SCOUT is None:
        _DEFAULT_SCOUT = TrendScout()
    return _DEFAULT_SCOUT.topic_match(brief_text=brief_text, top_k=top_k)
