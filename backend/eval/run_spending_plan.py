"""Offline spending-plan evaluation & hyperparameter tuning (NO LLM in loop).

Usage:
  # Development tuning & evaluation (first 4 weeks of tuning period ONLY):
  python -m eval.run_spending_plan

  # One-time final evaluation (first 5 weeks of final test, ONLY after code freeze):
  python -m eval.run_spending_plan --final
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from eval.splits import build_evaluation_splits
from eval.tamper import TamperIndex, _apply_content_drift, _apply_missing_history, _apply_sudden_spike
from ml.campaign_auditor.agent import CampaignAuditor
from planner.config import PlannerParams, PlanningLimits
from planner.engine import (
    CampaignPlanner,
    PlannerContext,
    _solve_cp_sat,
    build_most_followed_baseline,
)

DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_PARAMS_OUT = BACKEND_ROOT / "trained_models" / "planner" / "planner_params.json"
DEFAULT_RESULTS_DIR = BACKEND_ROOT / "results"

FIXED_BRIEFS: tuple[tuple[str, str], ...] = (
    (
        "tech_reviews",
        "smartphone camera battery laptop review unboxing comparison tech price performance india",
    ),
    (
        "gaming",
        "bgmi gta minecraft free fire gameplay esports tournament pc mobile gaming highlights india",
    ),
)


def _realized_views_next_28d(
    future_posts_by_creator: dict[str, list[float]],
    alloc: dict[str, int],
    *,
    zero_out_creators: set[str] | None = None,
) -> tuple[float, float, int, int]:
    """Sum views of first `posts_bought` posts published in [plan_date, plan_date + 28d).

    Any bought post never published earns 0 views; money allocated to `zero_out_creators`
    (Auditor stress test) also earns 0 views while its cost remains spent.
    """
    total_views = 0.0
    total_posts_bought = 0
    total_posts_published = 0
    for cid, posts in alloc.items():
        total_posts_bought += int(posts)
        if zero_out_creators and cid in zero_out_creators:
            continue
        vals = future_posts_by_creator.get(cid, [])
        taken = vals[: int(posts)]
        total_posts_published += len(taken)
        total_views += float(sum(taken))
    return total_views, float(total_views / max(total_posts_bought, 1)), total_posts_bought, total_posts_published


def _build_future_lookup(df: pd.DataFrame, plan_date: pd.Timestamp) -> dict[str, list[float]]:
    end = plan_date + pd.Timedelta(days=28)
    sub = df[(df["published_at"] >= plan_date) & (df["published_at"] < end)].sort_values(
        ["channel_id", "published_at"], kind="mergesort"
    )
    out: dict[str, list[float]] = {}
    for cid, grp in sub.groupby("channel_id"):
        out[str(cid)] = grp["views"].astype(float).clip(lower=0.0).tolist()
    return out


def _apply_pre_date_tampering(
    base_hist_df: pd.DataFrame,
    eligible_ids: list[str],
    plan_date: pd.Timestamp,
    seed: int,
) -> tuple[pd.DataFrame, set[str], dict[str, str]]:
    """Tamper 20% of eligible creators changing ONLY posts strictly before `plan_date`."""
    rng = np.random.default_rng(seed)
    pre_df = base_hist_df[base_hist_df["published_at"] < plan_date].copy()
    post_df = base_hist_df[base_hist_df["published_at"] >= plan_date].copy()

    n_tamper = max(3, int(round(0.20 * len(eligible_ids))))
    n_tamper = min(n_tamper, len(eligible_ids))
    chosen = [str(c) for c in rng.choice(sorted(eligible_ids), size=n_tamper, replace=False)]

    # Build tamper index strictly on pre-date histories for dissimilar donor lookup
    t_idx = TamperIndex(pre_df, min_posts=10)
    pre_parts = []
    tampered_types: dict[str, str] = {}
    chosen_set = set(chosen)

    for cid, grp in pre_df.groupby("channel_id", sort=True):
        cid_s = str(cid)
        g = grp.sort_values("published_at", kind="mergesort").reset_index(drop=True)
        if cid_s not in chosen_set:
            pre_parts.append(g)
            continue
        pos = chosen.index(cid_s) % 3
        if pos == 0 and cid_s in t_idx.spike_eligible:
            t_df, _ = _apply_sudden_spike(g, rng)
            tampered_types[cid_s] = "sudden_spike"
        elif pos == 1 and len(g) >= 10:
            t_df, _ = _apply_missing_history(g, rng)
            tampered_types[cid_s] = "missing_history"
        else:
            donors = t_idx.donor_candidates.get(cid_s) or [x for x in t_idx.creator_ids if x != cid_s]
            donor_id = str(donors[int(rng.integers(0, len(donors)))])
            t_df, _ = _apply_content_drift(g, t_idx.histories[donor_id], donor_id, rng)
            tampered_types[cid_s] = "content_drift"
        pre_parts.append(t_df)

    out_df = pd.concat(pre_parts + [post_df], ignore_index=True)
    out_df["published_at"] = pd.to_datetime(out_df["published_at"], utc=True)
    return out_df, set(tampered_types.keys()), tampered_types


def _bootstrap_creator_plan_diff_ci(
    scenario_rows: list[dict[str, Any]],
    key_a: str,
    key_b: str,
    *,
    n_resamples: int = 1000,
    seed: int = 2027,
) -> dict[str, Any]:
    """Bootstrap over ALL creators appearing in either plan A or plan B (1000 resamples)."""
    creator_deltas: dict[str, float] = {}
    for sc in scenario_rows:
        f_lookup = sc["future_lookup"]
        a_alloc = sc["allocs"][key_a]
        b_alloc = sc["allocs"][key_b]
        zero_set = sc.get("zero_out_creators")
        for cid in set(a_alloc.keys()) | set(b_alloc.keys()):
            va, _, _, _ = _realized_views_next_28d(f_lookup, {cid: a_alloc[cid]} if cid in a_alloc else {}, zero_out_creators=zero_set)
            vb, _, _, _ = _realized_views_next_28d(f_lookup, {cid: b_alloc[cid]} if cid in b_alloc else {}, zero_out_creators=zero_set)
            creator_deltas[cid] = creator_deltas.get(cid, 0.0) + (va - vb)

    if not creator_deltas:
        return {"point_diff_total": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_creators": 0, "n_resamples": n_resamples}

    arr = np.array(list(creator_deltas.values()), dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    # Resample creators with replacement and sum realized view delta across resampled pool
    boots = np.array([float(np.sum(arr[rng.integers(0, n, size=n)])) for _ in range(n_resamples)], dtype=float)
    return {
        "point_diff_total": round(float(np.sum(arr)), 1),
        "point_diff_per_scenario": round(float(np.sum(arr) / max(len(scenario_rows), 1)), 1),
        "ci_low": round(float(np.quantile(boots, 0.025)), 1),
        "ci_high": round(float(np.quantile(boots, 0.975)), 1),
        "n_creators": int(n),
        "n_resamples": int(n_resamples),
    }


def _reweight_candidates(
    raw_cands: list[dict[str, Any]],
    *,
    beta: float,
    trust_threshold: float,
    risk_lambda: float,
) -> list[dict[str, Any]]:
    out = []
    for c in raw_cands:
        if c["trust_score"] < trust_threshold:
            continue
        t_mult = max(0.50, 1.0 + beta * c["trend_delta"])
        adj_low = max(0.0, c["raw_low_views"] * c["trust_score"] * t_mult)
        adj_mid = max(0.0, c["raw_mid_views"] * c["trust_score"] * t_mult)
        adj_high = max(adj_mid, c["raw_high_views"] * c["trust_score"] * t_mult)
        out.append(
            {
                **c,
                "adj_low_views": adj_low,
                "adj_mid_views": adj_mid,
                "adj_high_views": adj_high,
                "adj_half_width": 0.5 * (adj_high - adj_low),
                "trend_multiplier": t_mult,
                "value_per_inr": (adj_mid - risk_lambda * 0.5 * (adj_high - adj_low)) / max(c["unit_cost_inr"], 1),
            }
        )
    return out


def _evaluate_suite(
    planner: CampaignPlanner,
    raw_df: pd.DataFrame,
    plan_dates: list[pd.Timestamp],
    params: PlannerParams,
    limits: PlanningLimits,
    *,
    run_auditor_stress: bool = True,
    seed: int = 2027,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    methods = (
        "full",
        "baseline_most_followed",
        "baseline_usual",
        "no_trend_scout",
        "no_influencer_intel",
        "no_auditor",
    )
    totals = {m: {"views": 0.0, "cost": 0, "posts_bought": 0, "posts_pub": 0, "n_feasible": 0} for m in methods}
    scenarios: list[dict[str, Any]] = []
    stress_full_views = 0.0
    stress_no_aud_views = 0.0
    stress_full_wasted_inr = 0
    stress_no_aud_wasted_inr = 0
    stress_details = []

    for w_idx, pdate in enumerate(plan_dates):
        f_lookup = _build_future_lookup(raw_df, pdate)
        for b_name, brief_text in FIXED_BRIEFS:
            # Evaluate base candidates once per (date, brief) with trust_threshold=0 to reuse across ablations
            c_full_raw, _, _ = planner.evaluate_pool(
                brief_text,
                pdate,
                params=PlannerParams(risk_lambda=params.risk_lambda, trend_beta=0.0, trust_threshold=0.0),
                limits=limits,
            )
            c_usual_raw, _, _ = planner.evaluate_pool(
                brief_text,
                pdate,
                params=PlannerParams(risk_lambda=0.0, trend_beta=0.0, trust_threshold=0.0),
                limits=limits,
                skip_trend=True,
                skip_audit=True,
                use_baseline_intel=True,
            )

            # Build allocations for every method
            c_full = _reweight_candidates(c_full_raw, beta=params.trend_beta, trust_threshold=params.trust_threshold, risk_lambda=params.risk_lambda)
            c_no_trend = _reweight_candidates(c_full_raw, beta=0.0, trust_threshold=params.trust_threshold, risk_lambda=params.risk_lambda)
            c_no_aud = []
            for c in c_full_raw:
                tm = max(0.50, 1.0 + params.trend_beta * c["trend_delta"])
                al, am, ah = c["raw_low_views"] * tm, c["raw_mid_views"] * tm, c["raw_high_views"] * tm
                c_no_aud.append({**c, "trust_score": 1.0, "adj_low_views": al, "adj_mid_views": am, "adj_high_views": ah, "adj_half_width": 0.5 * (ah - al)})

            c_no_intel = []
            for c in c_usual_raw:
                # Merge full trust + trend from c_full_raw where available
                ref = next((x for x in c_full_raw if x["creator_id"] == c["creator_id"]), None)
                if ref is None or ref["trust_score"] < params.trust_threshold:
                    continue
                tm = max(0.50, 1.0 + params.trend_beta * ref["trend_delta"])
                al, am, ah = c["raw_low_views"] * ref["trust_score"] * tm, c["raw_mid_views"] * ref["trust_score"] * tm, c["raw_high_views"] * ref["trust_score"] * tm
                c_no_intel.append({**c, "adj_low_views": al, "adj_mid_views": am, "adj_high_views": ah, "adj_half_width": 0.5 * (ah - al)})

            allocs = {
                "full": _solve_cp_sat(c_full, limits, risk_lambda=params.risk_lambda)[0],
                "baseline_most_followed": build_most_followed_baseline(c_usual_raw, limits),
                "baseline_usual": _solve_cp_sat(c_usual_raw, limits, risk_lambda=0.0)[0],
                "no_trend_scout": _solve_cp_sat(c_no_trend, limits, risk_lambda=params.risk_lambda)[0],
                "no_influencer_intel": _solve_cp_sat(c_no_intel, limits, risk_lambda=params.risk_lambda)[0],
                "no_auditor": _solve_cp_sat(c_no_aud, limits, risk_lambda=params.risk_lambda)[0],
            }

            meta_map = planner.ctx.channel_meta
            sc_metrics = {}
            for m in methods:
                a = allocs[m]
                cost = sum(meta_map[cid]["unit_cost_inr"] * p for cid, p in a.items())
                v, _, pb, pp = _realized_views_next_28d(f_lookup, a)
                totals[m]["views"] += v
                totals[m]["cost"] += cost
                totals[m]["posts_bought"] += pb
                totals[m]["posts_pub"] += pp
                if a:
                    totals[m]["n_feasible"] += 1
                sc_metrics[m] = {"views": round(v, 1), "cost_inr": int(cost), "posts_bought": pb, "posts_published": pp}

            scenarios.append(
                {
                    "plan_date": pdate.isoformat(),
                    "brief": b_name,
                    "eligible_count": len(c_usual_raw),
                    "allocs": allocs,
                    "future_lookup": f_lookup,
                    "metrics": sc_metrics,
                }
            )

            # Auditor stress test: tamper 20% of eligible creators pre-plan_date; spend on them earns 0!
            if run_auditor_stress and len(c_usual_raw) >= 10:
                elig_ids = [c["creator_id"] for c in c_usual_raw]
                t_hist, tampered_set, t_types = _apply_pre_date_tampering(
                    raw_df, elig_ids, pdate, seed=seed + w_idx * 100 + (0 if b_name == "tech_reviews" else 50)
                )
                t_auditor = CampaignAuditor(history_df=t_hist)
                tc_full, _, _ = planner.evaluate_pool(
                    brief_text,
                    pdate,
                    params=params,
                    limits=limits,
                    auditor_override=t_auditor,
                    override_history_df=t_hist,
                )
                tc_no_aud, _, _ = planner.evaluate_pool(
                    brief_text,
                    pdate,
                    params=PlannerParams(risk_lambda=params.risk_lambda, trend_beta=params.trend_beta, trust_threshold=0.0),
                    limits=limits,
                    auditor_override=t_auditor,
                    override_history_df=t_hist,
                    skip_audit=True,
                )
                ta_full = _solve_cp_sat(tc_full, limits, risk_lambda=params.risk_lambda)[0]
                ta_no = _solve_cp_sat(tc_no_aud, limits, risk_lambda=params.risk_lambda)[0]

                vf, _, _, _ = _realized_views_next_28d(f_lookup, ta_full, zero_out_creators=tampered_set)
                vn, _, _, _ = _realized_views_next_28d(f_lookup, ta_no, zero_out_creators=tampered_set)
                wf = sum(meta_map[cid]["unit_cost_inr"] * p for cid, p in ta_full.items() if cid in tampered_set)
                wn = sum(meta_map[cid]["unit_cost_inr"] * p for cid, p in ta_no.items() if cid in tampered_set)

                stress_full_views += vf
                stress_no_aud_views += vn
                stress_full_wasted_inr += wf
                stress_no_aud_wasted_inr += wn
                stress_details.append(
                    {
                        "plan_date": pdate.isoformat(),
                        "brief": b_name,
                        "n_tampered": len(tampered_set),
                        "full_views": round(vf, 1),
                        "no_auditor_views": round(vn, 1),
                        "full_wasted_inr": int(wf),
                        "no_auditor_wasted_inr": int(wn),
                    }
                )

    n_sc = max(len(scenarios), 1)
    method_summary = {
        m: {
            "total_views": round(t["views"], 1),
            "avg_views_per_scenario": round(t["views"] / n_sc, 1),
            "total_cost_inr": int(t["cost"]),
            "views_per_1000_inr": round((t["views"] / max(t["cost"], 1)) * 1000.0, 2),
            "posts_bought": int(t["posts_bought"]),
            "posts_published": int(t["posts_pub"]),
            "publish_rate_pct": round((t["posts_pub"] / max(t["posts_bought"], 1)) * 100.0, 1),
            "scenarios_feasible": int(t["n_feasible"]),
        }
        for m, t in totals.items()
    }

    ci_vs_mf = _bootstrap_creator_plan_diff_ci(scenarios, "full", "baseline_most_followed", seed=seed)
    ci_vs_usual = _bootstrap_creator_plan_diff_ci(scenarios, "full", "baseline_usual", seed=seed + 1)
    ci_vs_no_trend = _bootstrap_creator_plan_diff_ci(scenarios, "full", "no_trend_scout", seed=seed + 2)
    ci_vs_no_intel = _bootstrap_creator_plan_diff_ci(scenarios, "full", "no_influencer_intel", seed=seed + 3)
    ci_vs_no_aud = _bootstrap_creator_plan_diff_ci(scenarios, "full", "no_auditor", seed=seed + 4)

    summary = {
        "n_scenarios": len(scenarios),
        "plan_dates": [d.isoformat() for d in plan_dates],
        "methods": method_summary,
        "bootstrap_95ci_full_minus_baseline": {
            "vs_most_followed": ci_vs_mf,
            "vs_baseline_usual": ci_vs_usual,
            "vs_no_trend_scout": ci_vs_no_trend,
            "vs_no_influencer_intel": ci_vs_no_intel,
            "vs_no_auditor": ci_vs_no_aud,
        },
        "auditor_stress_test_20pct_tampered": {
            "n_scenarios": len(stress_details),
            "full_total_views": round(stress_full_views, 1),
            "no_auditor_total_views": round(stress_no_aud_views, 1),
            "views_saved_by_auditor": round(stress_full_views - stress_no_aud_views, 1),
            "full_wasted_inr": int(stress_full_wasted_inr),
            "no_auditor_wasted_inr": int(stress_no_aud_wasted_inr),
            "wasted_inr_avoided": int(stress_no_aud_wasted_inr - stress_full_wasted_inr),
            "details": stress_details,
        },
    }
    return summary, scenarios


def run_dev_tuning(args: argparse.Namespace) -> dict[str, Any]:
    raw = pd.read_parquet(args.input)
    raw["channel_id"] = raw["channel_id"].astype(str)
    raw["published_at"] = pd.to_datetime(raw["published_at"], utc=True)
    split = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)

    # STRICT ISOLATION: drop ALL final-test & immature rows before tuning!
    dev_raw = raw[raw["published_at"] < split.test_start].copy()
    ctx = PlannerContext(history_df=dev_raw, unseen_ids=split.unseen_creator_ids)
    planner = CampaignPlanner(ctx)
    limits = PlanningLimits()
    plan_dates = [split.tuning_start + pd.Timedelta(days=7 * w) for w in range(4)]

    # Precompute raw candidate pools strictly before each dev plan date
    precomputed = []
    for pdate in plan_dates:
        f_lookup = _build_future_lookup(dev_raw, pdate)
        for b_name, brief_text in FIXED_BRIEFS:
            cands, _, _ = planner.evaluate_pool(
                brief_text,
                pdate,
                params=PlannerParams(risk_lambda=0.0, trend_beta=0.0, trust_threshold=0.0),
                limits=limits,
            )
            precomputed.append((pdate, b_name, cands, f_lookup))

    # Compact 27-point grid over (lambda, beta, trust_threshold) on development dates ONLY
    max_views = -1.0
    grid_logs: list[dict[str, Any]] = []
    for lam in (0.0, 0.10, 0.25):
        for beta in (0.0, 0.10, 0.30):
            for thr in (0.20, 0.35, 0.50):
                tot_v = 0.0
                for _pdate, _bname, cands, f_lookup in precomputed:
                    rw = _reweight_candidates(cands, beta=beta, trust_threshold=thr, risk_lambda=lam)
                    alloc, _ = _solve_cp_sat(rw, limits, risk_lambda=lam, time_limit_s=2.0)
                    v, _, _, _ = _realized_views_next_28d(f_lookup, alloc)
                    tot_v += v
                grid_logs.append(
                    {"risk_lambda": lam, "trend_beta": beta, "trust_threshold": thr, "dev_total_views": round(tot_v, 1)}
                )
                if tot_v > max_views:
                    max_views = tot_v

    # Documented selection rule: within 2% of best dev views, maximize risk_lambda, then trend_beta, then minimize trust_threshold.
    cutoff_2pct = 0.98 * max_views
    eligible_grid = [g for g in grid_logs if g["dev_total_views"] >= cutoff_2pct]
    chosen_row = max(
        eligible_grid,
        key=lambda g: (float(g["risk_lambda"]), float(g["trend_beta"]), -float(g["trust_threshold"])),
    )
    best_cfg = {
        "risk_lambda": float(chosen_row["risk_lambda"]),
        "trend_beta": float(chosen_row["trend_beta"]),
        "trust_threshold": float(chosen_row["trust_threshold"]),
    }

    best_params = PlannerParams(**best_cfg)
    args.params_out.parent.mkdir(parents=True, exist_ok=True)
    args.params_out.write_text(json.dumps(best_cfg, indent=2), encoding="utf-8")

    summary, scenarios = _evaluate_suite(planner, dev_raw, plan_dates, best_params, limits, run_auditor_stress=True, seed=2027)

    # Risk width example: find two eligible creators with similar raw_mid_views but different range width
    # where the planner selected (or assigned more posts to) the narrower-range creator!
    risk_example = None
    best_width_ratio = 1.0
    for pdate, b_name, cands_raw, _fl in precomputed:
        rw = _reweight_candidates(
            cands_raw, beta=best_params.trend_beta, trust_threshold=best_params.trust_threshold, risk_lambda=best_params.risk_lambda
        )
        alloc, _ = _solve_cp_sat(rw, limits, risk_lambda=best_params.risk_lambda, time_limit_s=2.0)
        for i, a in enumerate(rw):
            pa = alloc.get(a["creator_id"], 0)
            if pa == 0:
                continue
            wa = float(a["raw_high_views"] - a["raw_low_views"])
            for b in rw:
                if a["creator_id"] == b["creator_id"] or a["tier"] != b["tier"]:
                    continue
                pb = alloc.get(b["creator_id"], 0)
                if pb >= pa:
                    continue
                ma, mb = max(a["raw_mid_views"], 1.0), max(b["raw_mid_views"], 1.0)
                if abs(ma - mb) / max(ma, mb) > 0.25:
                    continue
                wb = float(b["raw_high_views"] - b["raw_low_views"])
                if wb <= wa * 1.15:
                    continue
                ratio = wb / max(wa, 1.0)
                if ratio > best_width_ratio:
                    best_width_ratio = ratio
                    risk_example = {
                        "plan_date": pdate.isoformat(),
                        "brief": b_name,
                        "tier": a["tier"],
                        "chosen_creator": {
                            "creator_id": a["creator_id"],
                            "name": a["name"],
                            "posts": pa,
                            "unit_cost_inr": a["unit_cost_inr"],
                            "raw_mid_views": round(ma, 1),
                            "raw_low_views": round(a["raw_low_views"], 1),
                            "raw_high_views": round(a["raw_high_views"], 1),
                            "range_width_views": round(wa, 1),
                            "adj_obj_per_post": round(a["adj_mid_views"] - best_params.risk_lambda * a["adj_half_width"], 1),
                            "trust_score": round(a["trust_score"], 4),
                        },
                        "unchosen_or_lower_creator": {
                            "creator_id": b["creator_id"],
                            "name": b["name"],
                            "posts": pb,
                            "unit_cost_inr": b["unit_cost_inr"],
                            "raw_mid_views": round(mb, 1),
                            "raw_low_views": round(b["raw_low_views"], 1),
                            "raw_high_views": round(b["raw_high_views"], 1),
                            "range_width_views": round(wb, 1),
                            "adj_obj_per_post": round(b["adj_mid_views"] - best_params.risk_lambda * b["adj_half_width"], 1),
                            "trust_score": round(b["trust_score"], 4),
                        },
                        "width_ratio": round(ratio, 2),
                        "why": (
                            f"Same tier ({a['tier']}) and comparable expected views ({ma:,.0f} vs {mb:,.0f}), "
                            f"but {a['name']} has a {ratio:.2f}x narrower prediction range "
                            f"({wa:,.0f} vs {wb:,.0f} views), giving a higher uncertainty-penalized score "
                            f"under risk_lambda={best_params.risk_lambda}."
                        ),
                    }

    report = {
        "evaluated_on": "tuning_first_4_weeks_ONLY_final_test_untouched",
        "generated_at": datetime.now(UTC).isoformat(),
        "selection_rule": (
            "Among all grid points with dev_total_views >= 0.98 * max_dev_views, "
            "pick highest risk_lambda, then highest trend_beta, then lowest trust_threshold."
        ),
        "max_dev_total_views": round(max_views, 1),
        "two_pct_cutoff_views": round(cutoff_2pct, 1),
        "best_params_selected_on_dev": best_cfg,
        "tuning_grid_size": len(grid_logs),
        "all_grid": grid_logs,
        "top_5_grid": sorted(grid_logs, key=lambda r: r["dev_total_views"], reverse=True)[:5],
        "risk_width_example": risk_example,
        **summary,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    (args.results_dir / "spending_plan_dev.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_final_eval(args: argparse.Namespace) -> dict[str, Any]:
    raw = pd.read_parquet(args.input)
    raw["channel_id"] = raw["channel_id"].astype(str)
    raw["published_at"] = pd.to_datetime(raw["published_at"], utc=True)
    split = build_evaluation_splits(raw, unseen_path=args.unseen_json, unseen_seed=2027)

    mature_raw = raw[raw["published_at"] <= split.maturity_cutoff].copy()
    saved_cfg = json.loads(args.params_out.read_text(encoding="utf-8"))
    params = PlannerParams(**saved_cfg)
    limits = PlanningLimits()
    ctx = PlannerContext(history_df=mature_raw, unseen_ids=split.unseen_creator_ids)
    planner = CampaignPlanner(ctx)
    plan_dates = [split.test_start + pd.Timedelta(days=7 * w) for w in range(5)]

    summary, _ = _evaluate_suite(planner, mature_raw, plan_dates, params, limits, run_auditor_stress=True, seed=2027)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_file = args.results_dir / f"final_spending_plan_{ts}.json"
    args.results_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "evaluated_on": "FINAL_TEST_ONCE_5_WEEKS",
        "generated_at": datetime.now(UTC).isoformat(),
        "frozen_params": saved_cfg,
        **summary,
    }
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Spending-plan offline evaluation.")
    parser.add_argument("--final", action="store_true")
    parser.add_argument("--input", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--unseen-json", type=Path, default=DEFAULT_UNSEEN)
    parser.add_argument("--params-out", type=Path, default=DEFAULT_PARAMS_OUT)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()

    rep = run_final_eval(args) if args.final else run_dev_tuning(args)
    print(f"[SPENDING PLAN] evaluated_on={rep['evaluated_on']} scenarios={rep['n_scenarios']}")
    if "all_grid" in rep:
        sel = rep["best_params_selected_on_dev"]
        print(f"  Max dev views: {rep['max_dev_total_views']:,.0f} | 2% cutoff: {rep['two_pct_cutoff_views']:,.0f}")
        print("  GRID (views | lambda | beta | trust_thr | within_2% | chosen):")
        for g in sorted(rep["all_grid"], key=lambda r: (-r["dev_total_views"], -r["risk_lambda"], -r["trend_beta"], r["trust_threshold"])):
            w2 = g["dev_total_views"] >= rep["two_pct_cutoff_views"]
            is_ch = (g["risk_lambda"] == sel["risk_lambda"] and g["trend_beta"] == sel["trend_beta"] and g["trust_threshold"] == sel["trust_threshold"])
            mark = " <-- CHOSEN" if is_ch else ""
            print(f"    {g['dev_total_views']:12,.0f} | {g['risk_lambda']:.2f}   | {g['trend_beta']:.2f} | {g['trust_threshold']:.2f}      | {str(w2):5s}{mark}")
        print(f"  Best dev params (2% rule): {sel}")
    for m, s in rep["methods"].items():
        print(f"  {m:24s}: total_views={s['total_views']:12,.0f} cost={s['total_cost_inr']:10,} pub={s['posts_published']}/{s['posts_bought']} ({s['publish_rate_pct']}%)")
    for k, ci in rep["bootstrap_95ci_full_minus_baseline"].items():
        print(f"  CI full - {k:20s}: diff={ci['point_diff_total']:+12,.0f} 95%CI=[{ci['ci_low']:+12,.0f}, {ci['ci_high']:+12,.0f}] (cr={ci['n_creators']})")
    st = rep["auditor_stress_test_20pct_tampered"]
    print(f"  Auditor stress (20% tampered): full={st['full_total_views']:,.0f} vs no_aud={st['no_auditor_total_views']:,.0f} | wasted INR {st['full_wasted_inr']:,} vs {st['no_auditor_wasted_inr']:,}")
    if rep.get("risk_width_example"):
        print(f"  RISK EXAMPLE: {rep['risk_width_example']['why']}")
        print(f"    Chosen:   {rep['risk_width_example']['chosen_creator']}")
        print(f"    Compared: {rep['risk_width_example']['unchosen_or_lower_creator']}")


if __name__ == "__main__":
    main()
