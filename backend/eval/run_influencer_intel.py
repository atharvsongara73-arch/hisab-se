"""Train, tune (train+tuning ONLY), calibrate (CQR), and optionally evaluate Influencer Intel.

Usage:
  # Development & tuning (STRICTLY never reads final-test target rows):
  python -m eval.run_influencer_intel

  # One-time final evaluation AFTER code freeze:
  python -m eval.run_influencer_intel --final
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.baselines import UsualResultBaseline
from eval.metrics import (
    bootstrap_creator_ci,
    bootstrap_creator_diff_ci,
    check_range_requirement,
    interval_coverage,
    interval_width,
    mae,
    rmse,
)
from eval.splits import build_evaluation_splits
from ml.influencer_intel.features import (
    BriefFitEncoder,
    CaptionTextEncoder,
    assemble_model_matrix,
    build_base_feature_frame,
    simulate_plan_briefs,
)
from ml.influencer_intel.model import (
    TUNING_TRIALS,
    QuantileLGBMModel,
    compute_age_sample_weights,
    cross_conformal_tuning_bounds,
    target_to_views,
)

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_MODEL_DIR = BACKEND_ROOT / "trained_models" / "influencer_intel"
DEFAULT_RESULTS_DIR = BACKEND_ROOT / "results"
MIN_ALLOWED_POSTS = 10


def _evaluate_cohort(
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_low: np.ndarray,
    y_mid: np.ndarray,
    y_high: np.ndarray,
    usual_views: np.ndarray,
    baseline_low: float,
    baseline_high: float,
    *,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> dict:
    if len(df_meta) == 0:
        return {"n_rows": 0, "n_creators": 0, "error": "empty_cohort"}

    eval_df = pd.DataFrame(
        {
            "channel_id": df_meta["channel_id"].astype(str).to_numpy(),
            "video_id": df_meta["video_id"].astype(str).to_numpy(),
            "follower_tier": (
                df_meta["follower_tier"].astype(str).to_numpy()
                if "follower_tier" in df_meta.columns
                else np.full(len(df_meta), "unknown")
            ),
            "published_at": pd.to_datetime(df_meta["published_at"], utc=True).astype(str).to_numpy(),
            "y_true": y_true,
            "y_low": y_low,
            "y_mid": y_mid,
            "y_high": y_high,
            "y_base_mid": np.zeros_like(y_true),
            "y_base_low": np.full_like(y_true, baseline_low),
            "y_base_high": np.full_like(y_true, baseline_high),
            "usual_views": usual_views,
            "views_true": target_to_views(y_true, usual_views),
            "views_pred_mid": target_to_views(y_mid, usual_views),
            "views_pred_low": target_to_views(y_low, usual_views),
            "views_pred_high": target_to_views(y_high, usual_views),
        }
    )
    eval_df["abs_err"] = np.abs(eval_df["y_true"] - eval_df["y_mid"])

    model_mae_ci = bootstrap_creator_ci(
        eval_df, lambda s: mae(s["y_true"], s["y_mid"]), n_resamples=n_resamples, seed=seed
    )
    base_mae_ci = bootstrap_creator_ci(
        eval_df, lambda s: mae(s["y_true"], s["y_base_mid"]), n_resamples=n_resamples, seed=seed
    )
    # Positive improvement means model beats baseline (baseline_mae - model_mae > 0)
    imp_ci = bootstrap_creator_diff_ci(
        eval_df,
        lambda s: mae(s["y_true"], s["y_base_mid"]),
        lambda s: mae(s["y_true"], s["y_mid"]),
        n_resamples=n_resamples,
        seed=seed,
    )
    cov_ci = bootstrap_creator_ci(
        eval_df,
        lambda s: interval_coverage(s["y_true"], s["y_low"], s["y_high"]),
        n_resamples=n_resamples,
        seed=seed + 1,
    )
    base_cov = interval_coverage(eval_df["y_true"], eval_df["y_base_low"], eval_df["y_base_high"])
    m_width = interval_width(eval_df["y_low"], eval_df["y_high"])
    b_width = interval_width(eval_df["y_base_low"], eval_df["y_base_high"])
    range_check = check_range_requirement(
        cov_ci.point_estimate,
        m_width["mean_width"],
        baseline_mean_width=b_width["mean_width"],
    )

    # Post-hoc error breakdown by follower band (NEVER used as a model feature!)
    by_band: dict[str, dict] = {}
    for band in ("nano", "micro", "mid", "macro", "mega"):
        sub = eval_df[eval_df["follower_tier"] == band]
        if sub.empty:
            continue
        by_band[band] = {
            "n_rows": int(len(sub)),
            "n_creators": int(sub["channel_id"].nunique()),
            "mae": round(mae(sub["y_true"], sub["y_mid"]), 5),
            "baseline_mae": round(mae(sub["y_true"], sub["y_base_mid"]), 5),
            "coverage_80": round(interval_coverage(sub["y_true"], sub["y_low"], sub["y_high"]), 5),
            "mean_width": round(interval_width(sub["y_low"], sub["y_high"])["mean_width"], 5),
        }

    worst_20 = [
        {
            "channel_id": r["channel_id"],
            "video_id": r["video_id"],
            "follower_tier": r["follower_tier"],
            "published_at": r["published_at"],
            "y_true": round(float(r["y_true"]), 4),
            "y_pred_mid": round(float(r["y_mid"]), 4),
            "abs_err": round(float(r["abs_err"]), 4),
            "views_true": round(float(r["views_true"]), 1),
            "views_pred_mid": round(float(r["views_pred_mid"]), 1),
            "usual_views": round(float(r["usual_views"]), 1),
        }
        for r in eval_df.sort_values("abs_err", ascending=False).head(20).to_dict(orient="records")
    ]

    return {
        "n_rows": int(len(eval_df)),
        "n_creators": int(eval_df["channel_id"].nunique()),
        "mae": model_mae_ci.to_dict(),
        "rmse": round(rmse(eval_df["y_true"], eval_df["y_mid"]), 5),
        "baseline_mae": base_mae_ci.to_dict(),
        "mae_improvement_vs_baseline": imp_ci.to_dict(),
        "coverage_80": cov_ci.to_dict(),
        "baseline_coverage_80": round(base_cov, 5),
        "mean_width": round(m_width["mean_width"], 5),
        "median_width": round(m_width["median_width"], 5),
        "baseline_mean_width": round(b_width["mean_width"], 5),
        "range_check": range_check,
        "views_mae": round(mae(eval_df["views_true"], eval_df["views_pred_mid"]), 1),
        "error_by_follower_band": by_band,
        "worst_20_posts": worst_20,
    }


def _tune_single_mode(
    mode: Literal["post", "plan"],
    train_df: pd.DataFrame,
    tuning_seen_df: pd.DataFrame,
    tuning_unseen_df: pd.DataFrame,
    tuning_unseen_3_df: pd.DataFrame,
    *,
    train_end_ts: pd.Timestamp,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> tuple[dict, dict]:
    """Run <=20 tuning trials strictly on train & tuning_seen; report read-only unseen diagnostic."""
    cap_enc = CaptionTextEncoder(n_components=16) if mode == "post" else None
    brief_enc = BriefFitEncoder() if mode == "plan" else None

    train_briefs = simulate_plan_briefs(train_df, seed=seed) if mode == "plan" else None
    tune_seen_briefs = simulate_plan_briefs(tuning_seen_df, seed=seed + 1) if mode == "plan" else None
    tune_unseen_briefs = (
        simulate_plan_briefs(tuning_unseen_df, seed=seed + 2) if mode == "plan" else None
    )
    tune_unseen_3_briefs = (
        simulate_plan_briefs(tuning_unseen_3_df, seed=seed + 3) if mode == "plan" else None
    )

    X_train, feat_cols = assemble_model_matrix(
        train_df,
        mode=mode,
        caption_encoder=cap_enc,
        brief_encoder=brief_enc,
        brief_texts=train_briefs,
        fit_encoders=True,
    )
    X_tune_seen, _ = assemble_model_matrix(
        tuning_seen_df,
        mode=mode,
        caption_encoder=cap_enc,
        brief_encoder=brief_enc,
        brief_texts=tune_seen_briefs,
        fit_encoders=False,
    )

    y_train = train_df["target_log_ratio"].to_numpy(dtype=float)
    y_tune_seen = tuning_seen_df["target_log_ratio"].to_numpy(dtype=float)
    c_tune_seen = tuning_seen_df["channel_id"].astype(str).to_numpy()

    # Fit Usual-Result baseline strictly on train_seen (scored >= 10 allowed earlier posts)
    bl = UsualResultBaseline().fit(train_df, target_col="target_log_ratio")
    base_lo = float(bl.interval.low)
    base_hi = float(bl.interval.high)

    trial_logs: list[dict] = []
    best_score = float("inf")
    best_model: QuantileLGBMModel | None = None
    best_trial: dict | None = None
    best_oof: tuple[np.ndarray, np.ndarray, np.ndarray, float] | None = None

    for cfg in TUNING_TRIALS:
        age_w = bool(cfg["age_weight"])
        params = {k: v for k, v in cfg.items() if k not in ("trial", "age_weight")}
        sw = compute_age_sample_weights(
            train_df["published_at"], train_end_ts, enabled=age_w
        )
        m = QuantileLGBMModel(params=params, feature_cols=feat_cols).fit(
            X_train, y_train, sample_weight=sw, seed=seed
        )
        lo_raw, mid, hi_raw = m.predict_raw(X_tune_seen)
        oof_lo, _, oof_hi, q_hat = cross_conformal_tuning_bounds(
            c_tune_seen, y_tune_seen, lo_raw, mid, hi_raw, n_splits=5, alpha=0.20
        )
        t_mae = mae(y_tune_seen, mid)
        t_cov = interval_coverage(y_tune_seen, oof_lo, oof_hi)
        t_wid = interval_width(oof_lo, oof_hi)["mean_width"]

        trial_logs.append(
            {
                "trial": cfg["trial"],
                "age_weight": age_w,
                "params": params,
                "tuning_seen_mae": round(t_mae, 5),
                "tuning_seen_oof_cov": round(t_cov, 5),
                "tuning_seen_oof_width": round(t_wid, 5),
                "q_hat_full_tuning": round(q_hat, 5),
            }
        )
        print(
            f"  [{mode.upper()}] trial {cfg['trial']:2d}/{len(TUNING_TRIALS)} "
            f"age_w={age_w} MAE={t_mae:.5f} cov={t_cov*100:.2f}% width={t_wid:.4f}",
            flush=True,
        )
        if t_mae < best_score:
            best_score = t_mae
            best_model = m
            best_trial = cfg
            best_oof = (oof_lo, mid, oof_hi, q_hat)

    assert best_model is not None and best_trial is not None and best_oof is not None
    oof_lo, best_mid, oof_hi, full_qhat = best_oof
    best_model.q_hat = full_qhat

    seen_report = _evaluate_cohort(
        tuning_seen_df,
        y_tune_seen,
        oof_lo,
        best_mid,
        oof_hi,
        tuning_seen_df["usual_views"].to_numpy(dtype=float),
        base_lo,
        base_hi,
        n_resamples=n_resamples,
        seed=seed,
    )

    # Read-only unseen creator evaluation on the TUNING date window (NEVER used for fitting/tuning/CQR!)
    unseen_report: dict = {"n_rows": 0}
    if not tuning_unseen_df.empty:
        X_tu, _ = assemble_model_matrix(
            tuning_unseen_df,
            mode=mode,
            caption_encoder=cap_enc,
            brief_encoder=brief_enc,
            brief_texts=tune_unseen_briefs,
            fit_encoders=False,
        )
        u_lo, u_mid, u_hi = best_model.predict_calibrated(X_tu)
        unseen_report = _evaluate_cohort(
            tuning_unseen_df,
            tuning_unseen_df["target_log_ratio"].to_numpy(dtype=float),
            u_lo,
            u_mid,
            u_hi,
            tuning_unseen_df["usual_views"].to_numpy(dtype=float),
            base_lo,
            base_hi,
            n_resamples=n_resamples,
            seed=seed,
        )

    unseen_3_report: dict = {"n_rows": 0}
    if not tuning_unseen_3_df.empty:
        X_tu3, _ = assemble_model_matrix(
            tuning_unseen_3_df,
            mode=mode,
            caption_encoder=cap_enc,
            brief_encoder=brief_enc,
            brief_texts=tune_unseen_3_briefs,
            fit_encoders=False,
        )
        u3_lo, u3_mid, u3_hi = best_model.predict_calibrated(X_tu3)
        unseen_3_report = _evaluate_cohort(
            tuning_unseen_3_df,
            tuning_unseen_3_df["target_log_ratio"].to_numpy(dtype=float),
            u3_lo,
            u3_mid,
            u3_hi,
            tuning_unseen_3_df["usual_views"].to_numpy(dtype=float),
            base_lo,
            base_hi,
            n_resamples=n_resamples,
            seed=seed,
        )

    bundle = {
        "mode": mode,
        "model_version": f"lgbm-cqr-{mode}-v1",
        "model": best_model,
        "feature_cols": feat_cols,
        "caption_encoder": cap_enc,
        "brief_encoder": brief_enc,
        "baseline_interval_train": {"low_q10": base_lo, "high_q90": base_hi},
        "best_trial": best_trial,
        "q_hat_full_tuning": full_qhat,
        "min_allowed_posts": MIN_ALLOWED_POSTS,
    }
    report = {
        "mode": mode,
        "model_version": bundle["model_version"],
        "feature_count": len(feat_cols),
        "best_trial": best_trial,
        "q_hat_full_tuning": round(full_qhat, 5),
        "baseline_interval_train": {
            "low_q10": round(base_lo, 5),
            "high_q90": round(base_hi, 5),
            "width": round(base_hi - base_lo, 5),
        },
        "trials": trial_logs,
        "tuning_seen_oof_cqr": seen_report,
        "tuning_unseen_readonly_all_posts": unseen_report,
        "tuning_unseen_readonly_latest_3": unseen_3_report,
    }
    return bundle, report


def run_dev_and_tune(args: argparse.Namespace) -> dict:
    raw = pd.read_parquet(args.input)
    split_bundle = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)

    # STRICT ISOLATION: drop ALL final-test and immature rows before building ANY features!
    dev_only_raw = raw[
        pd.to_datetime(raw["published_at"], utc=True) < split_bundle.test_start
    ].copy()
    base_full = build_base_feature_frame(dev_only_raw)
    base_cap3 = build_base_feature_frame(dev_only_raw, max_history_cap=3)

    is_unseen = base_full["channel_id"].astype(str).isin(split_bundle.unseen_creator_ids)
    pub = pd.to_datetime(base_full["published_at"], utc=True)

    train_df = base_full[
        (pub < split_bundle.tuning_start)
        & (~is_unseen)
        & (base_full["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_full["target_log_ratio"])
    ].copy()
    tuning_seen_df = base_full[
        (pub >= split_bundle.tuning_start)
        & (pub < split_bundle.test_start)
        & (~is_unseen)
        & (base_full["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_full["target_log_ratio"])
    ].copy()
    tuning_unseen_df = base_full[
        (pub >= split_bundle.tuning_start)
        & (pub < split_bundle.test_start)
        & is_unseen
        & (base_full["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_full["target_log_ratio"])
    ].copy()
    tuning_unseen_3_df = base_cap3[
        (pd.to_datetime(base_cap3["published_at"], utc=True) >= split_bundle.tuning_start)
        & (pd.to_datetime(base_cap3["published_at"], utc=True) < split_bundle.test_start)
        & base_cap3["channel_id"].astype(str).isin(split_bundle.unseen_creator_ids)
        & (base_cap3["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_cap3["target_log_ratio"])
    ].copy()

    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    modes_out = {}
    for mode in ("post", "plan"):
        bundle, rep = _tune_single_mode(
            mode,
            train_df,
            tuning_seen_df,
            tuning_unseen_df,
            tuning_unseen_3_df,
            train_end_ts=split_bundle.tuning_start,
            n_resamples=args.n_resamples,
            seed=2027,
        )
        joblib.dump(bundle, args.model_dir / f"{mode}_bundle.joblib")
        modes_out[mode] = rep

    report = {
        "evaluated_on": "train_and_tuning_ONLY_final_test_untouched",
        "generated_at": datetime.now(UTC).isoformat(),
        "split_dates": {
            "train_end_exclusive": split_bundle.tuning_start.isoformat(),
            "tuning_start": split_bundle.tuning_start.isoformat(),
            "tuning_end_exclusive": split_bundle.test_start.isoformat(),
            "final_test_start": split_bundle.test_start.isoformat(),
            "final_test_end_inclusive": split_bundle.maturity_cutoff.isoformat(),
        },
        "row_counts_scored_ge_10_allowed": {
            "train_seen": int(len(train_df)),
            "tuning_seen": int(len(tuning_seen_df)),
            "tuning_unseen_readonly": int(len(tuning_unseen_df)),
        },
        "models": modes_out,
    }
    out_file = args.results_dir / "influencer_intel_tuning.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_final_test(args: argparse.Namespace) -> dict:
    """One-time final test evaluation AFTER code freeze (requires saved bundles)."""
    raw = pd.read_parquet(args.input)
    split_bundle = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)

    mature_raw = raw[
        pd.to_datetime(raw["published_at"], utc=True) <= split_bundle.maturity_cutoff
    ].copy()
    base_full = build_base_feature_frame(mature_raw)
    base_cap3 = build_base_feature_frame(mature_raw, max_history_cap=3)

    pub_f = pd.to_datetime(base_full["published_at"], utc=True)
    is_unseen_f = base_full["channel_id"].astype(str).isin(split_bundle.unseen_creator_ids)

    test_seen_df = base_full[
        (pub_f >= split_bundle.test_start)
        & (~is_unseen_f)
        & (base_full["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_full["target_log_ratio"])
    ].copy()
    test_unseen_df = base_full[
        (pub_f >= split_bundle.test_start)
        & is_unseen_f
        & (base_full["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_full["target_log_ratio"])
    ].copy()

    pub_3 = pd.to_datetime(base_cap3["published_at"], utc=True)
    test_unseen_3_df = base_cap3[
        (pub_3 >= split_bundle.test_start)
        & base_cap3["channel_id"].astype(str).isin(split_bundle.unseen_creator_ids)
        & (base_cap3["raw_prior_allowed_count"] >= MIN_ALLOWED_POSTS)
        & np.isfinite(base_cap3["target_log_ratio"])
    ].copy()

    modes_out = {}
    for mode in ("post", "plan"):
        bundle = joblib.load(args.model_dir / f"{mode}_bundle.joblib")
        model: QuantileLGBMModel = bundle["model"]
        cap_enc = bundle.get("caption_encoder")
        brief_enc = bundle.get("brief_encoder")
        base_lo = float(bundle["baseline_interval_train"]["low_q10"])
        base_hi = float(bundle["baseline_interval_train"]["high_q90"])

        cohort_results = {}
        for cname, cdf, seed_off in [
            ("test_seen_scored", test_seen_df, 0),
            ("test_unseen_all_posts_scored", test_unseen_df, 1),
            ("test_unseen_latest_3_reported_only", test_unseen_3_df, 2),
        ]:
            if cdf.empty:
                cohort_results[cname] = {"n_rows": 0}
                continue
            briefs = simulate_plan_briefs(cdf, seed=2027 + seed_off) if mode == "plan" else None
            X_c, _ = assemble_model_matrix(
                cdf,
                mode=mode,
                caption_encoder=cap_enc,
                brief_encoder=brief_enc,
                brief_texts=briefs,
                fit_encoders=False,
            )
            lo, mid, hi = model.predict_calibrated(X_c)
            cohort_results[cname] = _evaluate_cohort(
                cdf,
                cdf["target_log_ratio"].to_numpy(dtype=float),
                lo,
                mid,
                hi,
                cdf["usual_views"].to_numpy(dtype=float),
                base_lo,
                base_hi,
                n_resamples=args.n_resamples,
                seed=2027,
            )
        modes_out[mode] = {
            "model_version": bundle["model_version"],
            "cohorts": cohort_results,
        }

    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = args.results_dir / f"final_influencer_intel_{ts}.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_on": "FINAL_TEST_ONCE",
        "generated_at": datetime.now(UTC).isoformat(),
        "models": modes_out,
    }
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Influencer Intel training/tuning/final eval.")
    parser.add_argument("--final", action="store_true", help="Run one-time final test evaluation.")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--n-resamples", type=int, default=1000)
    args = parser.parse_args()

    rep = run_final_test(args) if args.final else run_dev_and_tune(args)
    for mode, mdata in rep["models"].items():
        if args.final:
            print(f"[{mode.upper()}] final saved.")
        else:
            for key in (
                "tuning_seen_oof_cqr",
                "tuning_unseen_readonly_all_posts",
                "tuning_unseen_readonly_latest_3",
            ):
                c = mdata[key]
                if c.get("n_rows", 0) == 0:
                    continue
                print(
                    f"[{mode.upper()}] {key}: n={c['n_rows']} creators={c['n_creators']} "
                    f"MAE={c['mae']['point_estimate']} (base={c['baseline_mae']['point_estimate']}, "
                    f"imp={c['mae_improvement_vs_baseline']['point_estimate']} "
                    f"95%CI=[{c['mae_improvement_vs_baseline']['ci_low']}, {c['mae_improvement_vs_baseline']['ci_high']}]) "
                    f"Cov80={c['coverage_80']['point_estimate']*100:.2f}% "
                    f"Width={c['mean_width']:.4f} (base={c['baseline_mean_width']:.4f})"
                )


if __name__ == "__main__":
    main()
