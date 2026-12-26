"""Leakage, contract, and integrity tests for Influencer Intel, Trend Scout, and Campaign Auditor."""

from __future__ import annotations

import json
import py_compile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eval.splits import build_evaluation_splits, load_unseen_creators
from eval.tamper import DEV_SEEDS, EVAL_SEEDS, TamperIndex, generate_tamper_draw
from ml.campaign_auditor.agent import ALLOWED_FLAG_TYPES, CampaignAuditor
from ml.influencer_intel.features import (
    BANNED_MODEL_COLS,
    BriefFitEncoder,
    CaptionTextEncoder,
    assert_intel_features_clean,
    assemble_model_matrix,
    build_base_feature_frame,
)
from ml.influencer_intel.predictor import InfluencerIntelPredictor
from ml.trend_scout.agent import TrendScout
from ml.trend_scout.topics import load_topics

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
UNSEEN_PATH = BACKEND_ROOT / "data" / "unseen_creators.json"
TOPICS_PATH = BACKEND_ROOT / "data" / "topics.json"
INTEL_MODEL_DIR = BACKEND_ROOT / "trained_models" / "influencer_intel"
AUDITOR_BUNDLE_PATH = BACKEND_ROOT / "trained_models" / "campaign_auditor" / "auditor_bundle.joblib"


def _make_synthetic_creator_df() -> pd.DataFrame:
    """Create 2 creators with 30 posts each spaced every 3 days for sharp leakage tests."""
    rows = []
    start = pd.Timestamp("2025-01-01T10:00:00Z")
    for cid, base_v, niche in [("c_alpha", 1000.0, "gaming"), ("c_beta", 5000.0, "tech_reviews")]:
        for i in range(30):
            ts = start + pd.Timedelta(days=3 * i)
            title = (
                f"BGMI gameplay match {i} tournament highlights"
                if niche == "gaming"
                else f"Smartphone camera review laptop unboxing {i}"
            )
            rows.append(
                {
                    "channel_id": cid,
                    "subscriber_count": 50000 + i * 1000,
                    "video_id": f"{cid}_v{i}",
                    "published_at": ts,
                    "title": title,
                    "hashtags": [f"#{niche}", "#india"],
                    "tags": [niche, "review" if niche == "tech_reviews" else "bgmi"],
                    "duration_seconds": 600.0 + i * 5.0,
                    "views": base_v * (1.0 + 0.05 * (i % 5)),
                    "likes": 100.0 + i,
                    "comments": 10.0 + i,
                    "query_niche": niche,
                    "follower_tier": "mid",
                    "collected_at": start + pd.Timedelta(days=200),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 1. Influencer Intel leakage & contract tests
# ---------------------------------------------------------------------------


def test_banned_columns_guard_rejects_leakage_and_follower_count() -> None:
    for banned in ("channel_id", "subscriber_count", "follower_count", "views", "likes", "comments", "usual_views"):
        with pytest.raises(ValueError, match="leakage guard"):
            assert_intel_features_clean(["prior_allowed_count", banned])


def test_influencer_intel_features_ignore_future_recent_views_and_subscribers() -> None:
    df = _make_synthetic_creator_df()
    cutoff_idx = 20  # day 60 for c_alpha
    cutoff_ts = df.loc[(df["channel_id"] == "c_alpha")].iloc[cutoff_idx]["published_at"]

    base_clean = build_base_feature_frame(df)
    cap_enc = CaptionTextEncoder(n_components=4)
    brief_enc = BriefFitEncoder()

    X_post_clean, post_cols = assemble_model_matrix(
        base_clean, mode="post", caption_encoder=cap_enc, fit_encoders=True
    )
    X_plan_clean, plan_cols = assemble_model_matrix(
        base_clean,
        mode="plan",
        brief_encoder=brief_enc,
        brief_texts=["smartphone camera review"] * len(base_clean),
        fit_encoders=True,
    )

    assert not (set(post_cols) & BANNED_MODEL_COLS)
    assert not (set(plan_cols) & BANNED_MODEL_COLS)
    assert not any(c.startswith("caption_") for c in plan_cols)

    # Mutate: (1) views of posts <7 days before cutoff_ts, (2) posts >= cutoff_ts, (3) ALL subscriber_counts
    df_mut = df.copy()
    is_alpha = df_mut["channel_id"] == "c_alpha"
    recent_immature = is_alpha & (df_mut["published_at"] > cutoff_ts - pd.Timedelta(days=7)) & (df_mut["published_at"] < cutoff_ts)
    future_or_at = is_alpha & (df_mut["published_at"] >= cutoff_ts)
    df_mut.loc[recent_immature, "views"] = 99_999_999.0
    df_mut.loc[future_or_at, "views"] = 88_888_888.0
    df_mut["subscriber_count"] = 9_999_999_999
    # Also mutate title/duration of future posts strictly > cutoff_ts (and check PLAN ignores target caption)
    strictly_future = is_alpha & (df_mut["published_at"] > cutoff_ts)
    df_mut.loc[strictly_future, "title"] = "TOTALLY DIFFERENT FUTURE TEXT XYZ"
    df_mut.loc[future_or_at, "duration_seconds"] = 99999.0
    # Mutate target row caption for PLAN mode check
    at_target = is_alpha & (df_mut["published_at"] == cutoff_ts)
    df_mut.loc[at_target, "title"] = "FUTURE TARGET CAPTION UNKNOWN AT PLAN TIME"

    base_mut = build_base_feature_frame(df_mut)
    X_plan_mut, _ = assemble_model_matrix(
        base_mut,
        mode="plan",
        brief_encoder=brief_enc,
        brief_texts=["smartphone camera review"] * len(base_mut),
        fit_encoders=False,
    )
    # Restore target row's caption/duration to isolate future & <7d view invariance for POST
    row_mask = (base_clean["channel_id"] == "c_alpha") & (base_clean["published_at"] == cutoff_ts)
    r_idx = int(np.where(row_mask)[0][0])

    # Check PLAN features at target row are completely invariant!
    np.testing.assert_allclose(
        X_plan_clean.iloc[r_idx].to_numpy(dtype=float),
        X_plan_mut.iloc[r_idx].to_numpy(dtype=float),
        equal_nan=True,
    )
    assert base_clean.loc[r_idx, "usual_views"] == pytest.approx(base_mut.loc[r_idx, "usual_views"])

    # For POST mode, keep target's own caption & duration unchanged, verify ALL other mutations don't leak
    df_mut_post = df_mut.copy()
    df_mut_post.loc[at_target, "title"] = df.loc[at_target, "title"].values
    df_mut_post.loc[at_target, "duration_seconds"] = df.loc[at_target, "duration_seconds"].values
    base_mut_post = build_base_feature_frame(df_mut_post)
    X_post_mut, _ = assemble_model_matrix(
        base_mut_post, mode="post", caption_encoder=cap_enc, fit_encoders=False
    )
    np.testing.assert_allclose(
        X_post_clean.iloc[r_idx].to_numpy(dtype=float),
        X_post_mut.iloc[r_idx].to_numpy(dtype=float),
        equal_nan=True,
    )


@pytest.mark.skipif(
    not (INTEL_MODEL_DIR / "post_bundle.joblib").exists() or not (INTEL_MODEL_DIR / "plan_bundle.joblib").exists(),
    reason="Influencer Intel model bundles not trained yet.",
)
def test_influencer_intel_predictor_contract_and_future_invariance() -> None:
    df = _make_synthetic_creator_df()
    cutoff = pd.Timestamp("2025-03-05T10:00:00Z")

    pred_clean = InfluencerIntelPredictor(artifact_dir=INTEL_MODEL_DIR, history_df=df)
    res_plan_1 = pred_clean.predict("c_alpha", cutoff, mode="plan", brief="bgmi esports tournament")
    res_post_1 = pred_clean.predict("c_alpha", cutoff, mode="post", caption="BGMI live scrims", duration_seconds=900)

    required_keys = {
        "low",
        "mid",
        "high",
        "low_views",
        "mid_views",
        "high_views",
        "usual_result",
        "features_used",
    }
    assert required_keys.issubset(res_plan_1.keys())
    assert required_keys.issubset(res_post_1.keys())
    assert res_plan_1["low"] <= res_plan_1["mid"] <= res_plan_1["high"]
    assert res_post_1["low"] <= res_post_1["mid"] <= res_post_1["high"]
    assert not (set(res_plan_1["features_used"].keys()) & BANNED_MODEL_COLS)
    assert not (set(res_post_1["features_used"].keys()) & BANNED_MODEL_COLS)

    # Mutate future & <7d views + subscriber counts
    df_mut = df.copy()
    df_mut.loc[df_mut["published_at"] >= cutoff - pd.Timedelta(days=6), "views"] = 777_777_777.0
    df_mut["subscriber_count"] = 1
    pred_mut = InfluencerIntelPredictor(artifact_dir=INTEL_MODEL_DIR, history_df=df_mut)
    res_plan_2 = pred_mut.predict("c_alpha", cutoff, mode="plan", brief="bgmi esports tournament")
    res_post_2 = pred_mut.predict("c_alpha", cutoff, mode="post", caption="BGMI live scrims", duration_seconds=900)

    assert res_plan_1["mid"] == res_plan_2["mid"]
    assert res_plan_1["low"] == res_plan_2["low"]
    assert res_plan_1["high"] == res_plan_2["high"]
    assert res_post_1["mid"] == res_post_2["mid"]


def test_llm_baseline_compiles_without_running() -> None:
    path = BACKEND_ROOT / "eval" / "llm_baseline.py"
    assert path.exists()
    py_compile.compile(str(path), doraise=True)


# ---------------------------------------------------------------------------
# 2. Trend Scout leakage & contract tests
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not TOPICS_PATH.exists(), reason="data/topics.json not generated yet.")
def test_trend_scout_topics_frozen_pre_test_and_seen_only() -> None:
    payload = json.loads(TOPICS_PATH.read_text(encoding="utf-8"))
    topics = load_topics(TOPICS_PATH)
    assert len(topics) >= 60
    assert payload["only_seen_creators"] is True

    raw = pd.read_parquet(PARQUET_PATH)
    split_bundle = build_evaluation_splits(raw, unseen_path=UNSEEN_PATH, unseen_seed=2027)
    gen_before = pd.to_datetime(payload["generated_before"], utc=True)
    assert gen_before <= split_bundle.test_start


@pytest.mark.skipif(
    not (BACKEND_ROOT / "trained_models" / "trend_scout" / "trend_scout_bundle.joblib").exists(),
    reason="Trend Scout bundle not generated yet.",
)
def test_trend_scout_forecast_future_invariance_and_topic_match() -> None:
    from ml.trend_scout.topics import build_post_topic_membership

    raw = pd.read_parquet(PARQUET_PATH)
    split_bundle = build_evaluation_splits(raw, unseen_path=UNSEEN_PATH, unseen_seed=2027)
    as_of = split_bundle.tuning_start
    unseen = set(load_unseen_creators(UNSEEN_PATH))
    topics = load_topics(TOPICS_PATH)

    seen_df = raw[~raw["channel_id"].astype(str).isin(unseen)].copy()
    mem_1 = build_post_topic_membership(seen_df, topics)
    scout_1 = TrendScout(seen_membership_df=mem_1)
    fc_1 = scout_1.forecast(as_of, k=10)

    # Mutate all posts >= as_of (add massive fake surge after prediction date!)
    seen_mut = seen_df.copy()
    pub = pd.to_datetime(seen_mut["published_at"], utc=True)
    seen_mut.loc[pub >= as_of, "title"] = "bgmi valorant minecraft iphone review gaming"
    seen_mut.loc[pub >= as_of, "views"] = 999_999_999.0

    mem_2 = build_post_topic_membership(seen_mut, topics)
    scout_2 = TrendScout(seen_membership_df=mem_2)
    fc_2 = scout_2.forecast(as_of, k=10)

    assert len(fc_1) == 10
    assert [t["topic_id"] for t in fc_1] == [t["topic_id"] for t in fc_2]
    assert [t["predicted_growth"] for t in fc_1] == [t["predicted_growth"] for t in fc_2]

    tm = scout_1.topic_match("best gaming smartphone review camera battery bgmi")
    assert isinstance(tm, list) and len(tm) > 0
    assert {"topic_id", "label", "match_score"}.issubset(tm[0].keys())


# ---------------------------------------------------------------------------
# 3. Campaign Auditor tamper, seed-isolation, audit & fits_brief tests
# ---------------------------------------------------------------------------


def test_tamper_draw_counts_and_seed_isolation() -> None:
    assert set(DEV_SEEDS).isdisjoint(set(EVAL_SEEDS))
    assert len(DEV_SEEDS) == 200
    assert len(EVAL_SEEDS) == 20

    # Build a synthetic pool of 55 creators with 30 posts each
    rows = []
    start = pd.Timestamp("2025-01-01T00:00:00Z")
    for c_idx in range(55):
        topic = "gaming bgmi valorant esports" if c_idx % 2 == 0 else "smartphone laptop camera unboxing"
        for p in range(30):
            rows.append(
                {
                    "channel_id": f"ch_{c_idx:03d}",
                    "video_id": f"ch_{c_idx:03d}_p{p}",
                    "published_at": start + pd.Timedelta(days=4 * p),
                    "title": f"{topic} episode {p}",
                    "hashtags": [topic.split()[0]],
                    "tags": topic.split()[:2],
                    "duration_seconds": 500.0 + (c_idx % 5) * 60.0,
                    "views": 1000.0 * (1 + (c_idx % 4)),
                    "likes": 50.0,
                    "comments": 5.0,
                }
            )
    idx = TamperIndex(pd.DataFrame(rows))
    draw = generate_tamper_draw(idx, seed=42)
    assert len(draw.creator_ids) == 50
    counts = pd.Series(list(draw.labels.values())).value_counts(dropna=False).to_dict()
    assert counts.get("sudden_spike") == 3
    assert counts.get("missing_history") == 3
    assert counts.get("content_drift") == 4
    assert counts.get(None) == 40


@pytest.mark.skipif(not AUDITOR_BUNDLE_PATH.exists(), reason="Campaign Auditor bundle not trained yet.")
def test_campaign_auditor_audit_and_fits_brief_contract() -> None:
    df = _make_synthetic_creator_df()
    # Add an avoid-list word to c_alpha's latest post before cutoff
    df_bad = df.copy()
    cutoff = pd.Timestamp("2025-03-30T00:00:00Z")
    last_alpha_idx = df_bad[(df_bad["channel_id"] == "c_alpha") & (df_bad["published_at"] < cutoff)].index[-1]
    df_bad.loc[last_alpha_idx, "title"] = "BGMI gambling betting casino promo stream"

    auditor = CampaignAuditor(artifact_path=AUDITOR_BUNDLE_PATH, history_df=df_bad)
    audit_res = auditor.audit("c_beta", cutoff)
    assert 0.0 <= audit_res["trust_score"] <= 1.0
    assert isinstance(audit_res["flags"], list)
    for f in audit_res["flags"]:
        assert f["type"] in ALLOWED_FLAG_TYPES
        assert "evidence" in f
    assert isinstance(audit_res["explanation"], str)

    # Future mutation must NOT change audit()
    df_mut = df_bad.copy()
    df_mut.loc[df_mut["published_at"] >= cutoff, "views"] = 999_999_999.0
    auditor_mut = CampaignAuditor(artifact_path=AUDITOR_BUNDLE_PATH, history_df=df_mut)
    assert auditor_mut.audit("c_beta", cutoff)["trust_score"] == audit_res["trust_score"]

    # Deterministic fits_brief checks
    fit_good = auditor.fits_brief("c_beta", "smartphone camera review laptop unboxing", cutoff)
    assert fit_good["fits"] is True
    assert fit_good["score"] > 0.0

    fit_blocked = auditor.fits_brief("c_alpha", "BGMI gaming tournament highlights", cutoff)
    assert fit_blocked["fits"] is False
    assert any("blocked_by_avoid_list" in r for r in fit_blocked["reasons"])

    fit_mismatch = auditor.fits_brief("c_beta", "gardening pottery knitting recipes", cutoff)
    assert fit_mismatch["fits"] is False
    assert any("tfidf_similarity_below_threshold" in r for r in fit_mismatch["reasons"])
