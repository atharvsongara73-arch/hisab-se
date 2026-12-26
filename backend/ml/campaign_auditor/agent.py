"""Public Campaign Auditor agent exposing audit() and deterministic fits_brief()."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ml.campaign_auditor.features import AuditorTextEncoder, extract_creator_audit_features
from ml.campaign_auditor.model import AuditorEnsemble

BACKEND_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_AUDITOR_ARTIFACT = BACKEND_ROOT / "trained_models" / "campaign_auditor" / "auditor_bundle.joblib"
DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"

ALLOWED_FLAG_TYPES = ("sudden_spike", "missing_history", "content_drift")

# Fixed, transparent flag thresholds for human-readable audit explanations
SPIKE_MIN_2WK_RATIO_LOG = 1.10     # ~3.0x minimum lift across a 2-week window (>=2 posts)
SPIKE_ROBUST_Z_THRESH = 3.5
MISSING_SPAN_FRAC_THRESH = 0.22    # >=22% of total creator timeline in a single gap
MISSING_TYPICAL_RATIO_THRESH = 6.0
DRIFT_SELF_Z_THRESH = 1.8
DRIFT_WORD_COS_THRESH = 0.88
DRIFT_LV_Z_THRESH = 1.8

DEFAULT_BRIEF_FIT_THRESHOLD = 0.08
DEFAULT_AVOID_LIST: tuple[str, ...] = (
    "gambling",
    "betting",
    "casino",
    "scam",
    "hack",
    "crack",
    "nsfw",
)


def _extract_inline_avoid_terms(brief: str) -> list[str]:
    """Deterministically extract explicit 'avoid X' / 'no X' phrases if supplied."""
    found: list[str] = []
    for pat in (r"\bavoid\s+([a-z0-9_-]+)", r"\bexclude\s+([a-z0-9_-]+)"):
        for m in re.finditer(pat, brief.lower()):
            term = m.group(1).strip()
            if len(term) >= 3 and term not in ("any", "the", "this", "all"):
                found.append(term)
    return found


def build_flags_and_explanation(feats: dict[str, float], trust_score: float) -> tuple[list[dict], str]:
    flags: list[dict] = []

    if (
        feats["max_2wk_min_log_ratio"] >= SPIKE_MIN_2WK_RATIO_LOG
        or (feats["max_robust_z_log_views"] >= SPIKE_ROBUST_Z_THRESH and feats["jump_measure"] >= 3.0)
    ):
        mult = float(np.exp(feats["max_2wk_min_log_ratio"]))
        flags.append(
            {
                "type": "sudden_spike",
                "evidence": {
                    "max_2wk_min_multiple": round(mult, 2),
                    "max_robust_z_log_views": round(feats["max_robust_z_log_views"], 2),
                    "jump_measure": round(feats["jump_measure"], 2),
                },
            }
        )

    if (
        feats["longest_gap_span_fraction"] >= MISSING_SPAN_FRAC_THRESH
        and feats["longest_gap_vs_typical"] >= MISSING_TYPICAL_RATIO_THRESH
    ):
        flags.append(
            {
                "type": "missing_history",
                "evidence": {
                    "longest_gap_days": round(feats["longest_gap_days"], 1),
                    "median_gap_days": round(feats["median_gap_days"], 1),
                    "span_fraction": round(feats["longest_gap_span_fraction"], 3),
                    "gap_vs_typical": round(feats["longest_gap_vs_typical"], 2),
                },
            }
        )

    if (
        feats["topic_drift_self_z"] >= DRIFT_SELF_Z_THRESH
        or (
            feats["topic_drift_word_cosine"] >= DRIFT_WORD_COS_THRESH
            and feats["last5_vs_earlier_log_views_z"] >= DRIFT_LV_Z_THRESH
        )
    ):
        flags.append(
            {
                "type": "content_drift",
                "evidence": {
                    "topic_drift_word_cosine": round(feats["topic_drift_word_cosine"], 3),
                    "topic_drift_char_cosine": round(feats["topic_drift_char_cosine"], 3),
                    "topic_drift_self_z": round(feats["topic_drift_self_z"], 2),
                    "last5_vs_earlier_log_views_z": round(feats["last5_vs_earlier_log_views_z"], 2),
                },
            }
        )

    if not flags:
        if trust_score >= 0.70:
            explanation = (
                f"Creator history looks consistent (trust_score={trust_score:.2f}); "
                "no sudden spike, missing-history gap, or content-drift thresholds triggered."
            )
        else:
            explanation = (
                f"Elevated combined anomaly signal (trust_score={trust_score:.2f}), "
                "though no single hard rule threshold fired."
            )
    else:
        labels = ", ".join(f["type"] for f in flags)
        explanation = f"Flagged for {labels} (trust_score={trust_score:.2f})."

    return flags, explanation


class CampaignAuditor:
    """Loads frozen auditor ensemble and serves leak-free audit() and fits_brief()."""

    def __init__(
        self,
        artifact_path: Path = DEFAULT_AUDITOR_ARTIFACT,
        data_parquet: Path = DEFAULT_PARQUET,
        *,
        history_df: pd.DataFrame | None = None,
    ) -> None:
        bundle = joblib.load(artifact_path)
        self.ensemble: AuditorEnsemble = bundle["ensemble"]
        self.text_encoder: AuditorTextEncoder = bundle["text_encoder"]
        self.data_parquet = Path(data_parquet)
        self._history_df = history_df

    def _get_history(self) -> pd.DataFrame:
        if self._history_df is None:
            df = pd.read_parquet(self.data_parquet)
            df["channel_id"] = df["channel_id"].astype(str)
            df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
            self._history_df = df
        return self._history_df

    def _slice_creator_before(self, creator_id: str, as_of_date: str | pd.Timestamp) -> pd.DataFrame:
        cutoff = pd.to_datetime(as_of_date, utc=True)
        hist = self._get_history()
        return hist[
            (hist["channel_id"].astype(str) == str(creator_id))
            & (pd.to_datetime(hist["published_at"], utc=True) < cutoff)
        ].copy()

    def audit_dataframe(self, creator_history_df: pd.DataFrame) -> dict:
        feats = extract_creator_audit_features(creator_history_df, self.text_encoder)
        X = pd.DataFrame([feats])
        gb_p, iso_p, anom = self.ensemble.predict_components(X)
        trust = float(np.clip(1.0 - anom[0], 0.0, 1.0))
        flags, explanation = build_flags_and_explanation(feats, trust)
        return {
            "trust_score": round(trust, 4),
            "anomaly_score": round(float(anom[0]), 4),
            "gb_anomaly_prob": round(float(gb_p[0]), 4),
            "iso_anomaly_norm": round(float(iso_p[0]), 4),
            "flags": flags,
            "explanation": explanation,
        }

    def audit(self, creator_id: str, as_of_date: str | pd.Timestamp) -> dict:
        sub = self._slice_creator_before(creator_id, as_of_date)
        res = self.audit_dataframe(sub)
        res["creator_id"] = str(creator_id)
        res["as_of_date"] = pd.to_datetime(as_of_date, utc=True).isoformat()
        res["posts_analyzed"] = int(len(sub))
        return res

    def fits_brief(
        self,
        creator_id: str,
        brief: str,
        as_of_date: str | pd.Timestamp,
        *,
        avoid_terms: Iterable[str] | None = None,
        threshold: float = DEFAULT_BRIEF_FIT_THRESHOLD,
        recent_n: int = 15,
    ) -> dict:
        """Deterministic, explainable rule: TF-IDF similarity >= threshold AND no avoid-list hits."""
        sub = self._slice_creator_before(creator_id, as_of_date)
        sub = sub.sort_values("published_at", kind="mergesort").tail(recent_n)
        if sub.empty:
            return {
                "fits": False,
                "score": 0.0,
                "reasons": ["no_creator_history_before_as_of_date"],
            }

        title_parts = sub["title"].fillna("").astype(str).tolist() if "title" in sub.columns else []
        recent_text = " ".join(title_parts).strip()
        brief_clean = str(brief or "").strip()
        if not brief_clean or not recent_text:
            return {
                "fits": False,
                "score": 0.0,
                "reasons": ["empty_brief_or_recent_titles"],
            }

        # Use deterministic word TF-IDF similarity directly between brief and recent titles
        vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        try:
            mat = vec.fit_transform([brief_clean, recent_text])
            sim = float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
        except ValueError:
            sim = 0.0

        # Avoid-list block check (explicit list takes priority; else inline + default list)
        effective_avoid = (
            [t.strip().lower() for t in avoid_terms if str(t).strip()]
            if avoid_terms is not None
            else sorted(set(DEFAULT_AVOID_LIST) | set(_extract_inline_avoid_terms(brief_clean)))
        )
        lower_titles = recent_text.lower()
        hits = [
            term
            for term in effective_avoid
            if re.search(rf"\b{re.escape(term)}\b", lower_titles)
        ]

        reasons: list[str] = []
        if hits:
            reasons.append(f"blocked_by_avoid_list:{','.join(hits)}")
        if sim >= threshold:
            reasons.append(f"tfidf_similarity_ok:{sim:.3f}>={threshold:.3f}")
        else:
            reasons.append(f"tfidf_similarity_below_threshold:{sim:.3f}<{threshold:.3f}")

        fits = (not hits) and (sim >= threshold)
        return {
            "fits": bool(fits),
            "score": round(sim, 4),
            "reasons": reasons,
        }


_DEFAULT_AUDITOR: CampaignAuditor | None = None


def audit(creator_id: str, as_of_date: str | pd.Timestamp) -> dict:
    global _DEFAULT_AUDITOR
    if _DEFAULT_AUDITOR is None:
        _DEFAULT_AUDITOR = CampaignAuditor()
    return _DEFAULT_AUDITOR.audit(creator_id, as_of_date)


def fits_brief(
    creator_id: str,
    brief: str,
    as_of_date: str | pd.Timestamp,
    *,
    avoid_terms: Iterable[str] | None = None,
    threshold: float = DEFAULT_BRIEF_FIT_THRESHOLD,
) -> dict:
    global _DEFAULT_AUDITOR
    if _DEFAULT_AUDITOR is None:
        _DEFAULT_AUDITOR = CampaignAuditor()
    return _DEFAULT_AUDITOR.fits_brief(
        creator_id,
        brief,
        as_of_date,
        avoid_terms=avoid_terms,
        threshold=threshold,
    )
