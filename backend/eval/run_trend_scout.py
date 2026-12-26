"""Trend Scout backtest and topic builder (tuning ONLY by default; --final for one-time test).

Uses ONLY seen creators' posts (explicitly stated in the report).
Topics are extracted strictly from data before final_test_start and frozen to data/topics.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.splits import build_evaluation_splits
from ml.trend_scout.forecaster import (
    fit_and_predict_lagged_model,
    predict_holt_winters_ets,
    predict_last_month_fastest_baseline,
    score_top_k_hits,
    simulate_random_top_k,
    window_counts_at_date,
)
from ml.trend_scout.topics import build_and_save_topics, build_post_topic_membership, load_topics

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_TOPICS = BACKEND_ROOT / "data" / "topics.json"
DEFAULT_MODEL_DIR = BACKEND_ROOT / "trained_models" / "trend_scout"
DEFAULT_RESULTS_DIR = BACKEND_ROOT / "results"


def _eval_dates_5_weeks(
    membership_df: pd.DataFrame,
    topic_ids: list[str],
    start_date: pd.Timestamp,
    *,
    k: int = 10,
    seed: int = 2027,
) -> dict:
    dates = [start_date + pd.Timedelta(days=7 * w) for w in range(5)]
    methods = ("holt_winters_ets", "ridge", "lightgbm", "baseline_last_month_fastest")
    per_method_scores: dict[str, list[dict]] = {m: [] for m in methods}
    random_scores: list[float] = []
    last_models: dict[str, object] = {}

    for idx, d in enumerate(dates):
        truth = window_counts_at_date(membership_df, topic_ids, d)
        random_scores.append(simulate_random_top_k(truth, k=k, n_sims=1000, seed=seed + idx))

        ets_pred = predict_holt_winters_ets(membership_df, topic_ids, d)
        per_method_scores["holt_winters_ets"].append({"date": d.isoformat(), **score_top_k_hits(ets_pred, truth, k=k)})

        ridge_mdl, ridge_pred = fit_and_predict_lagged_model("ridge", membership_df, topic_ids, d, seed=seed)
        per_method_scores["ridge"].append({"date": d.isoformat(), **score_top_k_hits(ridge_pred, truth, k=k)})
        last_models["ridge"] = ridge_mdl

        lgb_mdl, lgb_pred = fit_and_predict_lagged_model("lightgbm", membership_df, topic_ids, d, seed=seed)
        per_method_scores["lightgbm"].append({"date": d.isoformat(), **score_top_k_hits(lgb_pred, truth, k=k)})
        last_models["lightgbm"] = lgb_mdl

        bl_pred = predict_last_month_fastest_baseline(membership_df, topic_ids, d)
        per_method_scores["baseline_last_month_fastest"].append(
            {"date": d.isoformat(), **score_top_k_hits(bl_pred, truth, k=k)}
        )

    summary = {}
    for m, wk_rows in per_method_scores.items():
        hits = [r["hits_at_k"] for r in wk_rows]
        summary[m] = {
            "avg_hits_top_10": round(float(np.mean(hits)), 3),
            "weekly_hits": hits,
            "weekly_details": wk_rows,
        }
    summary["random_choice_simulated"] = {
        "avg_hits_top_10": round(float(np.mean(random_scores)), 3),
        "weekly_expected": [round(float(x), 3) for x in random_scores],
    }
    return {"summary": summary, "models": last_models}


def run_tuning(args: argparse.Namespace) -> dict:
    raw = pd.read_parquet(args.input)
    split = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)

    # STRICT: seen creators ONLY, strictly BEFORE final_test_start!
    pub = pd.to_datetime(raw["published_at"], utc=True)
    seen_pre_test = raw[
        (pub < split.test_start)
        & (~raw["channel_id"].astype(str).isin(split.unseen_creator_ids))
    ].copy()

    topics_payload = build_and_save_topics(
        seen_pre_test,
        args.topics_json,
        target_topics=80,
        generated_before=split.test_start.isoformat(),
    )
    topics = topics_payload["topics"]
    topic_ids = [t["topic_id"] for t in topics]

    # Membership built strictly on pre-final-test seen creators (zero final test rows!)
    mem = build_post_topic_membership(seen_pre_test, topics)
    eval_out = _eval_dates_5_weeks(mem, topic_ids, split.tuning_start, k=10, seed=2027)
    summary = eval_out["summary"]

    # Pick best non-random model strictly on tuning_start 5-week average hits
    candidates = ("holt_winters_ets", "ridge", "lightgbm", "baseline_last_month_fastest")
    best_method = max(candidates, key=lambda m: summary[m]["avg_hits_top_10"])

    # Fit winning model on ALL pre-final-test seen data up to test_start for downstream / --final
    final_model = None
    if best_method in ("ridge", "lightgbm"):
        final_model, _ = fit_and_predict_lagged_model(
            best_method, mem, topic_ids, split.test_start, seed=2027
        )

    args.model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "best_method": best_method,
            "model": final_model,
            "unseen_creator_ids": sorted(split.unseen_creator_ids),
            "topic_count": len(topics),
            "trained_before": split.test_start.isoformat(),
        },
        args.model_dir / "trend_scout_bundle.joblib",
    )

    report = {
        "evaluated_on": "tuning_dates_ONLY_final_test_untouched",
        "only_seen_creators": True,
        "generated_at": datetime.now(UTC).isoformat(),
        "topics_file": str(args.topics_json),
        "topic_count": len(topics),
        "tuning_eval_dates": [
            (split.tuning_start + pd.Timedelta(days=7 * w)).isoformat() for w in range(5)
        ],
        "best_method_selected_on_tuning": best_method,
        "methods": summary,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "trend_scout_tuning.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_final(args: argparse.Namespace) -> dict:
    raw = pd.read_parquet(args.input)
    split = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)
    topics = load_topics(args.topics_json)
    topic_ids = [t["topic_id"] for t in topics]
    bundle = joblib.load(args.model_dir / "trend_scout_bundle.joblib")

    pub = pd.to_datetime(raw["published_at"], utc=True)
    seen_mature = raw[
        (pub <= split.maturity_cutoff)
        & (~raw["channel_id"].astype(str).isin(split.unseen_creator_ids))
    ].copy()
    mem = build_post_topic_membership(seen_mature, topics)
    eval_out = _eval_dates_5_weeks(mem, topic_ids, split.test_start, k=10, seed=2027)

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = args.results_dir / f"final_trend_scout_{ts}.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_on": "FINAL_TEST_ONCE",
        "only_seen_creators": True,
        "selected_method_from_tuning": bundle["best_method"],
        "generated_at": datetime.now(UTC).isoformat(),
        "methods": eval_out["summary"],
    }
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Trend Scout topic extraction & evaluation.")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--topics-json", type=Path, default=DEFAULT_TOPICS)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    rep = run_final(args) if args.final else run_tuning(args)
    print(f"Topics: {rep.get('topic_count', 'frozen')} | Best on tuning: {rep.get('best_method_selected_on_tuning', rep.get('selected_method_from_tuning'))}")
    for name, stats in rep["methods"].items():
        print(f"  {name}: avg_hits_top_10={stats['avg_hits_top_10']}")


if __name__ == "__main__":
    main()
