"""Real OR-Tools CP-SAT campaign planner powered by Influencer Intel, Trend Scout, and Campaign Auditor."""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Iterable, Literal

import numpy as np
import pandas as pd
from ortools.sat.python import cp_model

from app.core.pricing import get_cost_per_post_inr, get_follower_tier, is_mega_creator
from ml.campaign_auditor.agent import CampaignAuditor
from ml.influencer_intel.model import target_to_views
from ml.influencer_intel.predictor import InfluencerIntelPredictor
from ml.trend_scout.agent import TrendScout
from ml.trend_scout.topics import build_post_topic_membership, load_topics
from planner.config import PlannerParams, PlanningLimits
from planner.disagreements import detect_disagreements

BACKEND_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARQUET = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEFAULT_UNSEEN = BACKEND_ROOT / "data" / "unseen_creators.json"
DEFAULT_TITLES_JSON = BACKEND_ROOT.parent / "deploy" / "channel_titles.json"

ObjectiveMode = Literal[
    "full",
    "no_trend_scout",
    "no_auditor",
    "no_influencer_intel",
    "baseline_usual",
]


def _load_channel_titles_map() -> dict[str, str]:
    import json

    if DEFAULT_TITLES_JSON.exists():
        try:
            data = json.loads(DEFAULT_TITLES_JSON.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v).strip() for k, v in data.items() if str(v).strip()}
        except Exception:
            pass
    return {}


_CHANNEL_TITLES_MAP: dict[str, str] = _load_channel_titles_map()


def _make_creator_display(cid: str, tier: str) -> tuple[str, str]:
    """Display-only name from cached YouTube channels.list (falls back to channel ID)."""
    title = _CHANNEL_TITLES_MAP.get(str(cid))
    return (title if title else f"Channel {cid[-8:]} ({tier})"), cid


def _solve_cp_sat(
    candidates: list[dict[str, Any]],
    limits: PlanningLimits,
    *,
    risk_lambda: float,
    value_key_mid: str = "adj_mid_views",
    value_key_hw: str = "adj_half_width",
    time_limit_s: float = 5.0,
) -> tuple[dict[str, int], str]:
    """Solve integer post allocation maximizing sum_i posts_i * (mid_i - lambda * half_width_i)."""
    budget = int(limits.budget_inr)
    max_spend = limits.max_spend_per_creator_inr
    min_cr = int(limits.min_creators)
    max_mega = int(limits.max_mega_creators)
    max_posts = int(limits.max_posts_per_creator)

    # Filter creators whose single post exceeds per-creator cap or total budget
    feasible_pool = [
        c for c in candidates if c["unit_cost_inr"] <= min(max_spend, budget)
    ]
    if len(feasible_pool) < min_cr:
        return {}, "INFEASIBLE"

    model = cp_model.CpModel()
    x_vars: dict[int, cp_model.IntVar] = {}
    p_vars: dict[int, cp_model.IntVar] = {}

    scale = 100.0
    obj_terms = []
    cost_terms = []
    mega_terms = []

    for i, c in enumerate(feasible_pool):
        unit = int(c["unit_cost_inr"])
        max_p_here = min(max_posts, max_spend // unit, budget // unit)
        if max_p_here < 1:
            continue
        x = model.NewBoolVar(f"x_{i}")
        p = model.NewIntVar(0, max_p_here, f"p_{i}")
        model.Add(p >= x)
        model.Add(p <= max_p_here * x)

        x_vars[i] = x
        p_vars[i] = p
        cost_terms.append(p * unit)
        if c["is_mega"]:
            mega_terms.append(x)

        raw_val = float(c[value_key_mid]) - float(risk_lambda) * float(c[value_key_hw])
        # Floor tiny/negative values mildly so positive-budget feasible portfolios prefer higher views
        # while still preserving exact ordering across candidates.
        coeff = int(round(raw_val * scale))
        obj_terms.append(p * coeff)

    if len(x_vars) < min_cr:
        return {}, "INFEASIBLE"

    model.Add(sum(cost_terms) <= budget)
    model.Add(sum(x_vars.values()) >= min_cr)
    if mega_terms:
        model.Add(sum(mega_terms) <= max_mega)
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 2027
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {}, status_name

    alloc: dict[str, int] = {}
    for i, p_var in p_vars.items():
        cnt = int(solver.Value(p_var))
        if cnt > 0:
            alloc[feasible_pool[i]["creator_id"]] = cnt
    return alloc, status_name


def build_constraint_check(
    selected_rows: list[dict[str, Any]],
    limits: PlanningLimits,
) -> dict[str, Any]:
    budget = int(limits.budget_inr)
    total_cost = sum(int(r["cost"]) for r in selected_rows)
    mega_cnt = sum(1 for r in selected_rows if is_mega_creator(int(r["followers"]), limits.mega_creator_threshold))
    max_posts_used = max((int(r["posts"]) for r in selected_rows), default=0)
    max_creator_cost = max((int(r["cost"]) for r in selected_rows), default=0)
    max_share_inr = limits.max_spend_per_creator_inr
    util_pct = round((total_cost / budget) * 100.0, 2) if budget > 0 else 0.0

    rules = [
        {
            "rule": "total_budget_cap",
            "limit": f"<= INR {budget:,}",
            "actual": f"INR {total_cost:,}",
            "satisfied": total_cost <= budget,
        },
        {
            "rule": "min_creators",
            "limit": f">= {limits.min_creators}",
            "actual": str(len(selected_rows)),
            "satisfied": len(selected_rows) >= limits.min_creators,
        },
        {
            "rule": "max_mega_creators_1m_plus",
            "limit": f"<= {limits.max_mega_creators}",
            "actual": str(mega_cnt),
            "satisfied": mega_cnt <= limits.max_mega_creators,
        },
        {
            "rule": "max_posts_per_creator",
            "limit": f"<= {limits.max_posts_per_creator}",
            "actual": str(max_posts_used),
            "satisfied": all(1 <= int(r["posts"]) <= limits.max_posts_per_creator for r in selected_rows),
        },
        {
            "rule": "max_budget_share_per_creator",
            "limit": f"<= {limits.max_budget_share_per_creator * 100:.0f}% (INR {max_share_inr:,})",
            "actual": (
                f"INR {max_creator_cost:,} ({(max_creator_cost / budget) * 100:.2f}%)"
                if budget > 0
                else "INR 0 (0.00%)"
            ),
            "satisfied": max_creator_cost <= max_share_inr,
        },
    ]
    return {
        "all_satisfied": all(r["satisfied"] for r in rules),
        "budget_inr": budget,
        "total_cost_inr": total_cost,
        "remaining_budget_inr": max(0, budget - total_cost),
        "budget_utilization_pct": util_pct,
        "rules": rules,
    }


def _explain_infeasibility(
    candidates: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    limits: PlanningLimits,
) -> str:
    budget = int(limits.budget_inr)
    max_spend = limits.max_spend_per_creator_inr
    unit_ok = [c for c in candidates if c["unit_cost_inr"] <= min(max_spend, budget)]
    non_mega_ok = [c for c in unit_ok if not c["is_mega"]]
    mega_ok = [c for c in unit_ok if c["is_mega"]]
    max_selectable = len(non_mega_ok) + min(len(mega_ok), limits.max_mega_creators)

    reasons: list[str] = []
    if len(candidates) < limits.min_creators:
        reasons.append(
            f"Only {len(candidates)} creator(s) passed eligibility (3+ posts/28d, fits_brief, trust threshold), "
            f"below min_creators={limits.min_creators}."
        )
    if len(unit_ok) < limits.min_creators:
        reasons.append(
            f"Only {len(unit_ok)} eligible creator(s) have single-post rate <= per-creator cap INR {max_spend:,} "
            f"({limits.max_budget_share_per_creator*100:.0f}% of INR {budget:,})."
        )
    if max_selectable < limits.min_creators:
        reasons.append(
            f"After capping 1M+ creators at max_mega_creators={limits.max_mega_creators}, only {max_selectable} "
            f"eligible creator(s) remain (< min_creators={limits.min_creators})."
        )
    if max_selectable >= limits.min_creators:
        cheapest_costs = sorted(
            [c["unit_cost_inr"] for c in non_mega_ok]
        )
        # If not enough non-mega, pad with cheapest mega up to max_mega
        if len(cheapest_costs) < limits.min_creators:
            cheapest_costs += sorted(c["unit_cost_inr"] for c in mega_ok)[: limits.max_mega_creators]
        min_needed = sum(sorted(cheapest_costs)[: limits.min_creators])
        if min_needed > budget:
            reasons.append(
                f"Minimum cost to book {limits.min_creators} eligible creators is INR {min_needed:,}, "
                f"exceeding budget INR {budget:,}."
            )
    if not reasons:
        reasons.append(
            f"No feasible combination satisfied all constraints simultaneously (rejected={len(rejected)})."
        )
    return " ".join(reasons)


def _find_similar_creators_risk_example(
    candidates: list[dict[str, Any]],
    rejected: list[dict[str, Any]],
    selected_alloc: dict[str, int],
) -> dict[str, Any] | None:
    """Surface two similar-tier creators treated differently due to trust / risk."""
    selected_cands = [c for c in candidates if c["creator_id"] in selected_alloc]
    if not selected_cands:
        return None

    # First preference: same tier, selected clean creator vs rejected low-trust creator
    low_trust_rej = [r for r in rejected if r.get("rejection_code") == "low_trust_score"]
    best_pair = None
    best_dist = float("inf")
    for sel in selected_cands:
        for rej in low_trust_rej:
            if sel["tier"] != rej["tier"]:
                continue
            r_mid = max(float(rej.get("raw_mid_views", 1.0)), 1.0)
            s_mid = max(float(sel["raw_mid_views"]), 1.0)
            dist = abs(math.log(s_mid / r_mid))
            if dist < best_dist:
                best_dist = dist
                best_pair = (sel, rej, "rejected_for_low_trust")

    if best_pair is not None:
        sel, rej, kind = best_pair
        return {
            "comparison_type": kind,
            "tier": sel["tier"],
            "lower_risk_creator": {
                "creator_id": sel["creator_id"],
                "name": sel["name"],
                "followers": sel["followers"],
                "predicted_mid_views": round(float(sel["raw_mid_views"]), 1),
                "trust_score": round(float(sel["trust_score"]), 4),
                "posts_assigned": int(selected_alloc[sel["creator_id"]]),
                "audit_flags": sel["audit_flags"],
            },
            "higher_risk_creator": {
                "creator_id": rej["creator_id"],
                "name": rej["name"],
                "followers": rej["followers"],
                "predicted_mid_views": round(float(rej.get("raw_mid_views", 0.0)), 1),
                "trust_score": round(float(rej.get("trust_score", 0.0)), 4),
                "posts_assigned": 0,
                "audit_flags": rej.get("audit_flags", []),
            },
            "explanation": (
                f"Both are {sel['tier']}-tier creators with comparable reach "
                f"({sel['raw_mid_views']:,.0f} vs {rej.get('raw_mid_views', 0.0):,.0f} predicted views/post). "
                f"{sel['creator_id']} (trust={sel['trust_score']:.2f}) received "
                f"{selected_alloc[sel['creator_id']]} post(s), while {rej['creator_id']} "
                f"(trust={rej.get('trust_score', 0.0):.2f}) was excluded for audit risk."
            ),
        }

    # Fallback: same tier, higher-trust creator selected vs lower-trust creator getting fewer/0 posts
    other_cands = [c for c in candidates if c["trust_score"] < 0.99]
    for sel in selected_cands:
        for oth in other_cands:
            if sel["creator_id"] == oth["creator_id"] or sel["tier"] != oth["tier"]:
                continue
            if sel["trust_score"] - oth["trust_score"] < 0.05:
                continue
            p_sel = selected_alloc[sel["creator_id"]]
            p_oth = selected_alloc.get(oth["creator_id"], 0)
            if p_sel <= p_oth:
                continue
            dist = abs(math.log(max(sel["raw_mid_views"], 1.0) / max(oth["raw_mid_views"], 1.0)))
            if dist < best_dist:
                best_dist = dist
                best_pair = (sel, oth, "different_allocation_by_risk")

    if best_pair is not None:
        sel, oth, kind = best_pair
        p_oth = selected_alloc.get(oth["creator_id"], 0)
        return {
            "comparison_type": kind,
            "tier": sel["tier"],
            "lower_risk_creator": {
                "creator_id": sel["creator_id"],
                "name": sel["name"],
                "followers": sel["followers"],
                "predicted_mid_views": round(float(sel["raw_mid_views"]), 1),
                "trust_score": round(float(sel["trust_score"]), 4),
                "posts_assigned": int(selected_alloc[sel["creator_id"]]),
                "audit_flags": sel["audit_flags"],
            },
            "higher_risk_creator": {
                "creator_id": oth["creator_id"],
                "name": oth["name"],
                "followers": oth["followers"],
                "predicted_mid_views": round(float(oth["raw_mid_views"]), 1),
                "trust_score": round(float(oth["trust_score"]), 4),
                "posts_assigned": int(p_oth),
                "audit_flags": oth["audit_flags"],
            },
            "explanation": (
                f"Both are {sel['tier']}-tier creators with similar raw forecast "
                f"({sel['raw_mid_views']:,.0f} vs {oth['raw_mid_views']:,.0f} views/post), "
                f"but {sel['creator_id']} had higher trust ({sel['trust_score']:.2f} vs {oth['trust_score']:.2f}) "
                f"and received {selected_alloc[sel['creator_id']]} post(s) vs {p_oth}."
            ),
        }
    return None


def build_most_followed_baseline(
    eligible_candidates: list[dict[str, Any]],
    limits: PlanningLimits,
) -> dict[str, int]:
    """Problem-statement baseline: 1 post each most-to-least followed, repeating up to max_posts."""
    ordered = sorted(
        eligible_candidates,
        key=lambda c: (-int(c["followers"]), str(c["creator_id"])),
    )
    budget_left = int(limits.budget_inr)
    max_spend = limits.max_spend_per_creator_inr
    alloc: dict[str, int] = {}
    mega_selected = 0

    for _round in range(int(limits.max_posts_per_creator)):
        added_any = False
        for c in ordered:
            cid = str(c["creator_id"])
            unit = int(c["unit_cost_inr"])
            cur = alloc.get(cid, 0)
            if cur >= limits.max_posts_per_creator:
                continue
            if unit > budget_left:
                continue
            if (cur + 1) * unit > max_spend:
                continue
            if cur == 0 and c["is_mega"] and mega_selected >= limits.max_mega_creators:
                continue
            alloc[cid] = cur + 1
            budget_left -= unit
            if cur == 0 and c["is_mega"]:
                mega_selected += 1
            added_any = True
        if not added_any:
            break
    return alloc


class PlannerContext:
    """Shared loaded artifacts and history table for fast zero-leakage batch planning."""

    def __init__(
        self,
        *,
        data_parquet: Path = DEFAULT_PARQUET,
        history_df: pd.DataFrame | None = None,
        intel_predictor: InfluencerIntelPredictor | None = None,
        trend_scout: TrendScout | None = None,
        auditor: CampaignAuditor | None = None,
        unseen_ids: Iterable[str] = (),
    ) -> None:
        if history_df is None:
            df = pd.read_parquet(data_parquet)
        else:
            df = history_df.copy()
        df["channel_id"] = df["channel_id"].astype(str)
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        self.history_df = df

        self.intel = intel_predictor or InfluencerIntelPredictor(history_df=df)
        self.auditor = auditor or CampaignAuditor(history_df=df)
        if trend_scout is None:
            topics = load_topics(BACKEND_ROOT / "data" / "topics.json")
            unseen_set = set(str(x) for x in unseen_ids)
            seen_df = df[~df["channel_id"].isin(unseen_set)].copy() if unseen_set else df
            mem = build_post_topic_membership(seen_df, topics)
            self.trend = TrendScout(seen_membership_df=mem)
        else:
            self.trend = trend_scout

        # Static channel metadata (subscriber_count ONLY for rate card & display — NEVER passed to Intel!)
        meta_df = df.groupby("channel_id", sort=True).agg(
            subscriber_count=("subscriber_count", "max"),
            query_niche=("query_niche", "first") if "query_niche" in df.columns else ("channel_id", "first"),
        )
        self.channel_meta: dict[str, dict[str, Any]] = {}
        for cid, row in meta_df.iterrows():
            subs = int(row["subscriber_count"])
            tier = get_follower_tier(subs).value
            name, handle = _make_creator_display(str(cid), tier)
            self.channel_meta[str(cid)] = {
                "creator_id": str(cid),
                "name": name,
                "handle": handle,
                "followers": subs,
                "tier": tier,
                "unit_cost_inr": get_cost_per_post_inr(subs),
                "is_mega": is_mega_creator(subs),
                "niche": str(row["query_niche"]),
            }

        # Baseline p10/p90 from saved PLAN bundle (fitted strictly on train_seen!)
        bl = self.intel.plan_bundle["baseline_interval_train"]
        self.baseline_low_q10 = float(bl["low_q10"])
        self.baseline_high_q90 = float(bl["high_q90"])

        self._audit_cache: dict[tuple[str, str], dict[str, Any]] = {}
        self._forecast_cache: dict[str, dict[str, float]] = {}

    def get_forecast_map(self, as_of_ts: pd.Timestamp) -> dict[str, float]:
        key = as_of_ts.isoformat()
        if key not in self._forecast_cache:
            fc = self.trend.forecast(as_of_ts, k=100)
            self._forecast_cache[key] = {
                item["topic_id"]: float(item["predicted_growth"]) for item in fc
            }
        return self._forecast_cache[key]

    def get_audit(self, creator_id: str, as_of_ts: pd.Timestamp) -> dict[str, Any]:
        key = (str(creator_id), as_of_ts.isoformat())
        if key not in self._audit_cache:
            self._audit_cache[key] = self.auditor.audit(creator_id, as_of_ts)
        return self._audit_cache[key]


class CampaignPlanner:
    """Orchestrates real agents and solves OR-Tools CP-SAT campaign plans."""

    def __init__(self, context: PlannerContext) -> None:
        self.ctx = context

    def evaluate_pool(
        self,
        brief_text: str,
        as_of_date: str | pd.Timestamp,
        *,
        params: PlannerParams = PlannerParams(),
        limits: PlanningLimits = PlanningLimits(),
        creator_subset: Iterable[str] | None = None,
        auditor_override: CampaignAuditor | None = None,
        intel_override: InfluencerIntelPredictor | None = None,
        override_history_df: pd.DataFrame | None = None,
        skip_audit: bool = False,
        skip_trend: bool = False,
        use_baseline_intel: bool = False,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, int]]:
        """Score every creator using ONLY data strictly before `as_of_date`."""
        as_of_ts = pd.to_datetime(as_of_date, utc=True)
        hist = override_history_df if override_history_df is not None else self.ctx.history_df
        pub = hist["published_at"]
        window_28d_start = as_of_ts - pd.Timedelta(days=28)

        recent_counts = (
            hist[(pub >= window_28d_start) & (pub < as_of_ts)]
            .groupby("channel_id")
            .size()
            .to_dict()
        )

        excluded_set = set(params.excluded_creator_ids)
        pool_ids = sorted(self.ctx.channel_meta.keys())
        if creator_subset is not None:
            sub_set = set(str(x) for x in creator_subset)
            pool_ids = [c for c in pool_ids if c in sub_set]

        t0_trend = time.perf_counter()
        trend_ms = 0
        brief_topics: dict[str, float] = {}
        fc_map: dict[str, float] = {}
        if not skip_trend:
            fc_map = self.ctx.get_forecast_map(as_of_ts)
            for m in self.ctx.trend.topic_match(brief_text, top_k=12):
                brief_topics[m["topic_id"]] = float(m["match_score"])
        trend_ms = int((time.perf_counter() - t0_trend) * 1000)

        t_intel_total = 0.0
        t_audit_total = 0.0
        candidates: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        auditor_obj = auditor_override or self.ctx.auditor
        intel_obj = intel_override or self.ctx.intel

        for cid in pool_ids:
            meta = self.ctx.channel_meta[cid]
            recent_n = int(recent_counts.get(cid, 0))

            if cid in excluded_set:
                rejected.append(
                    {
                        **meta,
                        "rejection_code": "removed_by_manager",
                        "reason": "Explicitly removed by campaign manager override.",
                        "audit_flags": ["excluded_by_manager"],
                    }
                )
                continue

            if recent_n < limits.min_recent_posts_28d:
                rejected.append(
                    {
                        **meta,
                        "rejection_code": "not_enough_recent_posts_28d",
                        "reason": (
                            f"Only {recent_n} post(s) in the previous 28 days "
                            f"(requires >= {limits.min_recent_posts_28d})."
                        ),
                        "audit_flags": [],
                    }
                )
                continue

            # Deterministic brief-fit check (strictly < as_of_ts)
            ta = time.perf_counter()
            fit = auditor_obj.fits_brief(
                cid,
                brief_text,
                as_of_ts,
                avoid_terms=params.avoid_terms if params.avoid_terms else None,
                threshold=params.brief_fit_threshold,
            )
            t_audit_total += time.perf_counter() - ta
            if not fit["fits"]:
                rej_code = (
                    "avoid_list_blocked"
                    if any("blocked_by_avoid_list" in r for r in fit["reasons"])
                    else "brief_fit_below_threshold"
                )
                rejected.append(
                    {
                        **meta,
                        "rejection_code": rej_code,
                        "fit_score": float(fit["score"]),
                        "reason": f"Failed fits_brief ({', '.join(fit['reasons'])}).",
                        "audit_flags": [rej_code],
                    }
                )
                continue

            # Influencer Intel prediction (mode="plan", strictly < as_of_ts, NO follower count)
            ti = time.perf_counter()
            pred = intel_obj.predict(cid, as_of_ts, mode="plan", brief=brief_text)
            t_intel_total += time.perf_counter() - ti

            usual = pred.get("usual_result")
            if usual is None or pred.get("mid_views") is None:
                rejected.append(
                    {
                        **meta,
                        "rejection_code": "no_prior_history",
                        "reason": "No matured posts (7+ days earlier) before plan date to form usual baseline.",
                        "audit_flags": [],
                    }
                )
                continue

            if use_baseline_intel:
                low_v = float(target_to_views(self.ctx.baseline_low_q10, usual))
                mid_v = float(usual)
                high_v = float(target_to_views(self.ctx.baseline_high_q90, usual))
                y_mid = 0.0
            else:
                low_v = float(pred["low_views"])
                mid_v = float(pred["mid_views"])
                high_v = float(pred["high_views"])
                y_mid = float(pred["mid"])

            # Campaign Auditor trust score
            if skip_audit:
                trust = 1.0
                flag_types: list[str] = []
                audit_expl = "Auditor bypassed (ablation/baseline)."
            else:
                ta2 = time.perf_counter()
                aud = (
                    self.ctx.get_audit(cid, as_of_ts)
                    if auditor_override is None
                    else auditor_override.audit(cid, as_of_ts)
                )
                t_audit_total += time.perf_counter() - ta2
                trust = float(aud["trust_score"])
                flag_types = [str(f["type"]) for f in aud["flags"]]
                audit_expl = str(aud["explanation"])

            if not skip_audit and trust < params.trust_threshold:
                rejected.append(
                    {
                        **meta,
                        "rejection_code": "low_trust_score",
                        "trust_score": trust,
                        "raw_mid_views": mid_v,
                        "reason": (
                            f"Excluded by Campaign Auditor: trust_score={trust:.2f} "
                            f"< threshold {params.trust_threshold:.2f} ({audit_expl})"
                        ),
                        "audit_flags": flag_types or ["low_trust_score"],
                    }
                )
                continue

            # Trend Scout growth multiplier for matching topics
            trend_delta = 0.0
            matched_labels: list[str] = []
            if not skip_trend and fc_map:
                # Match creator's recent titles against brief topics and global forecast
                sub_titles = (
                    hist[
                        (hist["channel_id"] == cid)
                        & (pub < as_of_ts)
                    ]
                    .sort_values("published_at")
                    .tail(10)["title"]
                    .fillna("")
                    .astype(str)
                    .tolist()
                )
                creator_matches = self.ctx.trend.topic_match(" ".join(sub_titles), top_k=8)
                weighted_num = 0.0
                weighted_den = 0.0
                for cm in creator_matches:
                    tid = cm["topic_id"]
                    if tid not in fc_map:
                        continue
                    # Emphasize topics that also match the brief
                    w = float(cm["match_score"]) * (2.0 if tid in brief_topics else 0.5)
                    weighted_num += w * (fc_map[tid] - 1.0)
                    weighted_den += w
                    if tid in brief_topics:
                        matched_labels.append(cm["label"])
                if weighted_den > 0.0:
                    trend_delta = float(np.clip(weighted_num / weighted_den, -0.35, 1.50))

            trend_mult = max(0.50, 1.0 + params.trend_beta * trend_delta)
            adj_low = max(0.0, low_v * trust * trend_mult)
            adj_mid = max(0.0, mid_v * trust * trend_mult)
            adj_high = max(adj_mid, high_v * trust * trend_mult)
            adj_hw = 0.5 * (adj_high - adj_low)

            candidates.append(
                {
                    **meta,
                    "recent_posts_28d": recent_n,
                    "fit_score": float(fit["score"]),
                    "usual_result": float(usual),
                    "raw_low_views": low_v,
                    "raw_mid_views": mid_v,
                    "raw_high_views": high_v,
                    "y_mid": y_mid,
                    "trust_score": trust,
                    "audit_flags": flag_types,
                    "audit_explanation": audit_expl,
                    "trend_delta": trend_delta,
                    "trend_multiplier": trend_mult,
                    "matched_topics": matched_labels[:4],
                    "adj_low_views": adj_low,
                    "adj_mid_views": adj_mid,
                    "adj_high_views": adj_high,
                    "adj_half_width": adj_hw,
                    "value_per_inr": (adj_mid - params.risk_lambda * adj_hw) / max(meta["unit_cost_inr"], 1),
                }
            )

        timings = {
            "trend_scout": trend_ms,
            "influencer_intel": int(t_intel_total * 1000),
            "campaign_auditor": int(t_audit_total * 1000),
        }
        return candidates, rejected, timings

    def _materialize_plan(
        self,
        candidates: list[dict[str, Any]],
        rejected: list[dict[str, Any]],
        alloc: dict[str, int],
        solver_status: str,
        limits: PlanningLimits,
        params: PlannerParams,
        *,
        include_diagnostics: bool = True,
    ) -> dict[str, Any]:
        cand_by_id = {c["creator_id"]: c for c in candidates}
        selected_rows: list[dict[str, Any]] = []

        for cid, posts in sorted(
            alloc.items(),
            key=lambda kv: (-cand_by_id[kv[0]]["adj_mid_views"] * kv[1], kv[0]),
        ):
            c = cand_by_id[cid]
            cost = int(posts) * int(c["unit_cost_inr"])
            risk_score = round(float(np.clip(1.0 - c["trust_score"], 0.0, 1.0)), 4)
            risk_level = "low" if risk_score < 0.25 else ("medium" if risk_score < 0.55 else "high")
            reasons = [
                f"{posts} post(s) at INR {c['unit_cost_inr']:,}/post ({c['tier']} tier, {c['recent_posts_28d']} posts in last 28d).",
                f"Intel forecast: {c['raw_mid_views']:,.0f} views/post (usual {c['usual_result']:,.0f}, y_mid={c['y_mid']:+.3f}).",
                f"Audit trust_score={c['trust_score']:.2f}; brief_fit={c['fit_score']:.3f}.",
            ]
            if c["matched_topics"]:
                reasons.append(
                    f"Trend bonus x{c['trend_multiplier']:.3f} on topics: {', '.join(c['matched_topics'])}."
                )

            selected_rows.append(
                {
                    "creator_id": cid,
                    "name": c["name"],
                    "handle": c["handle"],
                    "followers": int(c["followers"]),
                    "tier": c["tier"],
                    "posts": int(posts),
                    "unit_cost_inr": int(c["unit_cost_inr"]),
                    "cost": cost,
                    "expected_result": {
                        "metric": "views",
                        "low": round(c["adj_low_views"] * posts, 1),
                        "mid": round(c["adj_mid_views"] * posts, 1),
                        "high": round(c["adj_high_views"] * posts, 1),
                    },
                    "risk": {
                        "level": risk_level,
                        "score": risk_score,
                        "summary": c["audit_explanation"],
                    },
                    "reasons": reasons,
                    "audit_flags": list(c["audit_flags"]),
                }
            )

        selected_ids = set(alloc.keys())
        all_rejected = list(rejected)
        # Add eligible creators not selected by optimizer with exact reason
        max_spend = limits.max_spend_per_creator_inr
        selected_mega = sum(1 for cid in selected_ids if cand_by_id[cid]["is_mega"])
        for c in candidates:
            cid = c["creator_id"]
            if cid in selected_ids:
                continue
            if c["unit_cost_inr"] > min(max_spend, limits.budget_inr):
                rej_code = "unit_cost_exceeds_per_creator_cap"
                reason = (
                    f"Single-post rate INR {c['unit_cost_inr']:,} exceeds per-creator cap "
                    f"INR {max_spend:,} ({limits.max_budget_share_per_creator*100:.0f}%)."
                )
            elif c["is_mega"] and selected_mega >= limits.max_mega_creators:
                rej_code = "mega_creator_cap_reached"
                reason = f"1M+ creator cap ({limits.max_mega_creators}) already filled by higher risk-adjusted peers."
            else:
                rej_code = "not_selected_by_optimizer"
                reason = (
                    f"Eligible (trust={c['trust_score']:.2f}, adj_mid={c['adj_mid_views']:,.0f}/post) "
                    f"but lower risk-adjusted views per INR ({c['value_per_inr']:.3f}) under budget."
                )
            all_rejected.append(
                {
                    "creator_id": cid,
                    "name": c["name"],
                    "handle": c["handle"],
                    "followers": int(c["followers"]),
                    "tier": c["tier"],
                    "unit_cost_inr": int(c["unit_cost_inr"]),
                    "rejection_code": rej_code,
                    "reason": reason,
                    "audit_flags": list(c["audit_flags"]),
                    "trust_score": c["trust_score"],
                    "raw_mid_views": c["raw_mid_views"],
                }
            )

        total_cost = sum(r["cost"] for r in selected_rows)
        total_low = round(sum(r["expected_result"]["low"] for r in selected_rows), 1)
        total_mid = round(sum(r["expected_result"]["mid"] for r in selected_rows), 1)
        total_high = round(sum(r["expected_result"]["high"] for r in selected_rows), 1)
        total_posts = sum(r["posts"] for r in selected_rows)
        constraint_check = build_constraint_check(selected_rows, limits)

        infeas_msg = None
        if not selected_rows:
            infeas_msg = _explain_infeasibility(candidates, rejected, limits)

        out: dict[str, Any] = {
            "solver_status": solver_status,
            "feasible": bool(selected_rows and constraint_check["all_satisfied"]),
            "infeasibility_explanation": infeas_msg,
            "selected_creators": selected_rows,
            "rejected_candidates": all_rejected,
            "totals": {
                "total_cost_inr": total_cost,
                "remaining_budget_inr": max(0, limits.budget_inr - total_cost),
                "total_posts": total_posts,
                "selected_creator_count": len(selected_rows),
                "expected_total": {
                    "metric": "views",
                    "low": total_low,
                    "mid": total_mid,
                    "high": total_high,
                },
            },
            "constraint_check": constraint_check,
        }

        if include_diagnostics:
            out["agent_disagreements"] = detect_disagreements(
                candidates,
                all_rejected,
                selected_ids,
                trust_threshold=params.trust_threshold,
                max_mega_creators=limits.max_mega_creators,
            )
            out["similar_creators_risk_example"] = _find_similar_creators_risk_example(
                candidates, all_rejected, alloc
            )
        return out

    def plan(
        self,
        brief_text: str,
        as_of_date: str | pd.Timestamp,
        *,
        params: PlannerParams = PlannerParams(),
        limits: PlanningLimits = PlanningLimits(),
        mode: ObjectiveMode = "full",
        include_ablations: bool = True,
        include_perturbations: bool = True,
        creator_subset: Iterable[str] | None = None,
        auditor_override: CampaignAuditor | None = None,
        override_history_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Run full agent pipeline, solve CP-SAT, and compute ablations & perturbations."""
        t_start = time.perf_counter()
        skip_trend = mode in ("no_trend_scout", "baseline_usual")
        skip_audit = mode in ("no_auditor", "baseline_usual")
        use_bl_intel = mode in ("no_influencer_intel", "baseline_usual")

        # Single fast evaluation pass with trust_threshold=0.0 so ablations & perturbations reuse agent outputs!
        eval_trust_thr = 0.0 if (include_ablations or include_perturbations) and mode == "full" else params.trust_threshold
        eval_params = PlannerParams(**{**params.__dict__, "trust_threshold": eval_trust_thr})
        all_pool, base_rejected, agent_ms = self.evaluate_pool(
            brief_text,
            as_of_date,
            params=eval_params,
            limits=limits,
            creator_subset=creator_subset,
            auditor_override=auditor_override,
            override_history_df=override_history_df,
            skip_trend=skip_trend,
            skip_audit=skip_audit,
            use_baseline_intel=use_bl_intel,
        )

        # Apply trust gate for the primary plan
        candidates = []
        rejected = list(base_rejected)
        for c in all_pool:
            if not skip_audit and c["trust_score"] < params.trust_threshold:
                rejected.append(
                    {
                        "creator_id": c["creator_id"],
                        "name": c["name"],
                        "handle": c["handle"],
                        "followers": int(c["followers"]),
                        "tier": c["tier"],
                        "unit_cost_inr": int(c["unit_cost_inr"]),
                        "rejection_code": "low_trust_score",
                        "trust_score": c["trust_score"],
                        "raw_mid_views": c["raw_mid_views"],
                        "reason": (
                            f"Excluded by Campaign Auditor: trust_score={c['trust_score']:.2f} "
                            f"< threshold {params.trust_threshold:.2f} ({c['audit_explanation']})"
                        ),
                        "audit_flags": list(c["audit_flags"]) or ["low_trust_score"],
                    }
                )
            else:
                candidates.append(c)

        t_opt = time.perf_counter()
        alloc, status = _solve_cp_sat(candidates, limits, risk_lambda=params.risk_lambda)
        opt_ms = int((time.perf_counter() - t_opt) * 1000)

        plan_dict = self._materialize_plan(
            candidates,
            rejected,
            alloc,
            status,
            limits,
            params,
            include_diagnostics=True,
        )
        base_mid = float(plan_dict["totals"]["expected_total"]["mid"])
        base_ids = set(alloc.keys())

        # Helper to reweight in-memory without re-running LightGBM / Auditor
        def _derive(
            *,
            drop_trend: bool = False,
            drop_audit: bool = False,
            drop_intel: bool = False,
            trust_thr: float = params.trust_threshold,
            lam: float = params.risk_lambda,
        ) -> list[dict[str, Any]]:
            out = []
            bl_lo = self.ctx.baseline_low_q10
            bl_hi = self.ctx.baseline_high_q90
            for c in all_pool:
                trust = 1.0 if drop_audit else float(c["trust_score"])
                if not drop_audit and trust < trust_thr:
                    continue
                if drop_intel:
                    usual = float(c["usual_result"])
                    lv = float(target_to_views(bl_lo, usual))
                    mv = usual
                    hv = float(target_to_views(bl_hi, usual))
                else:
                    lv, mv, hv = float(c["raw_low_views"]), float(c["raw_mid_views"]), float(c["raw_high_views"])
                tm = 1.0 if drop_trend else max(0.50, 1.0 + params.trend_beta * float(c["trend_delta"]))
                al, am, ah = max(0.0, lv * trust * tm), max(0.0, mv * trust * tm), max(0.0, hv * trust * tm)
                ah = max(am, ah)
                hw = 0.5 * (ah - al)
                out.append({
                    **c,
                    "trust_score": trust,
                    "adj_low_views": al,
                    "adj_mid_views": am,
                    "adj_high_views": ah,
                    "adj_half_width": hw,
                    "value_per_inr": (am - lam * hw) / max(c["unit_cost_inr"], 1),
                })
            return out

        # Ablations: plan with each agent removed individually (instant in-memory CP-SAT re-solves!)
        ablations: dict[str, dict[str, Any]] = {}
        if include_ablations and mode == "full":
            for agent_name in ("trend_scout", "influencer_intel", "campaign_auditor"):
                ab_cands = _derive(
                    drop_trend=(agent_name == "trend_scout"),
                    drop_audit=(agent_name == "campaign_auditor"),
                    drop_intel=(agent_name == "influencer_intel"),
                )
                ab_alloc, _ = _solve_cp_sat(ab_cands, limits, risk_lambda=params.risk_lambda)
                ab_mat = self._materialize_plan(
                    ab_cands, base_rejected, ab_alloc, "ABLAT", limits, params, include_diagnostics=False
                )
                ab_mid = float(ab_mat["totals"]["expected_total"]["mid"])
                ab_ids = set(ab_alloc.keys())
                diff_in = sorted(ab_ids - base_ids)
                diff_out = sorted(base_ids - ab_ids)
                ablations[agent_name] = {
                    "agent_removed": agent_name,
                    "total_cost_inr": ab_mat["totals"]["total_cost_inr"],
                    "selected_creator_count": ab_mat["totals"]["selected_creator_count"],
                    "expected_result_mid": ab_mid,
                    "selected_creator_names": [r["name"] for r in ab_mat["selected_creators"]],
                    "delta_summary": (
                        f"Removing {agent_name}: expected views {ab_mid - base_mid:+,.0f} "
                        f"({len(diff_in)} added, {len(diff_out)} removed)."
                    ),
                }
        plan_dict["plan_without_each_agent"] = ablations

        # What would change the plan: real re-solves under perturbations
        perturbations: list[str] = []
        if include_perturbations and mode == "full":
            low_thr = max(0.0, round(params.trust_threshold - 0.15, 2))
            specs = [
                (
                    f"Budget +20% (INR {int(limits.budget_inr * 1.2):,})",
                    PlanningLimits(**{**limits.__dict__, "budget_inr": int(limits.budget_inr * 1.2)}),
                    candidates,
                    params.risk_lambda,
                ),
                (
                    f"Budget -20% (INR {int(limits.budget_inr * 0.8):,})",
                    PlanningLimits(**{**limits.__dict__, "budget_inr": max(10_000, int(limits.budget_inr * 0.8))}),
                    candidates,
                    params.risk_lambda,
                ),
                (
                    f"max_mega_creators -> {limits.max_mega_creators + 1}",
                    PlanningLimits(**{**limits.__dict__, "max_mega_creators": limits.max_mega_creators + 1}),
                    candidates,
                    params.risk_lambda,
                ),
                (
                    "max_mega_creators -> 0",
                    PlanningLimits(**{**limits.__dict__, "max_mega_creators": 0}),
                    candidates,
                    params.risk_lambda,
                ),
                (
                    f"trust_threshold -> {low_thr}",
                    limits,
                    _derive(trust_thr=low_thr),
                    params.risk_lambda,
                ),
            ]
            for label, p_lim, pc, p_lam in specs:
                p_alloc, p_st = _solve_cp_sat(pc, p_lim, risk_lambda=p_lam)
                if not p_alloc:
                    perturbations.append(f"{label}: becomes infeasible ({p_st}).")
                    continue
                pc_map = {c["creator_id"]: c for c in pc}
                p_mid = sum(pc_map[k]["adj_mid_views"] * v for k, v in p_alloc.items())
                added = len(set(p_alloc.keys()) - base_ids)
                dropped = len(base_ids - set(p_alloc.keys()))
                perturbations.append(
                    f"{label}: {added} creator(s) added, {dropped} dropped; expected mid views {p_mid - base_mid:+,.0f}."
                )
        plan_dict["what_would_change_plan"] = perturbations

        plan_dict["eligible_candidate_count"] = len(candidates)
        plan_dict["latency_ms"] = {
            "total_ms": int((time.perf_counter() - t_start) * 1000),
            "agent_ms": agent_ms,
            "optimizer_ms": opt_ms,
        }
        return plan_dict
