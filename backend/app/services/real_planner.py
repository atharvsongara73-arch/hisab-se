"""Real planner adapter bridging backend/planner/ + services/llm.py into FastAPI."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import json
import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.database.models import Campaign
from app.schemas.plan import (
    AgentAblationPlanSchema,
    AgentDisagreementSchema,
    CampaignPlanSchema,
    ConstraintCheckSchema,
    ConstraintRuleCheckSchema,
    ExpectedResultSchema,
    LatencyBreakdownSchema,
    LLMCostSchema,
    PlannedCreatorSchema,
    RejectedCandidateSchema,
    RiskAssessmentSchema,
)
from planner.config import PlannerParams, PlanningLimits
from planner.engine import CampaignPlanner, PlannerContext
from services.llm import (
    LLMUsageTracker,
    classify_chat_action,
    narrate_chat_answer,
    parse_brief,
    resolve_disagreement,
)

logger = logging.getLogger("hisab_se.real_planner")

BACKEND_ROOT = Path(__file__).resolve().parents[2]
PARQUET_PATH = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEPLOY_POSTS_PATH = BACKEND_ROOT.parent / "deploy" / "minimal_creator_posts.csv.gz"
UNSEEN_PATH = BACKEND_ROOT / "data" / "unseen_creators.json"
PARAMS_PATH = BACKEND_ROOT / "trained_models" / "planner" / "planner_params.json"


@dataclass(frozen=True)
class RealPlanOutput:
    plan: CampaignPlanSchema
    assistant_reply: str | None = None
    active_overrides: dict[str, Any] | None = None


_PLANNER_INSTANCE: CampaignPlanner | None = None
_AS_OF_DEFAULT: pd.Timestamp | None = None


def _load_history_df() -> pd.DataFrame:
    if PARQUET_PATH.exists():
        return pd.read_parquet(PARQUET_PATH)
    if DEPLOY_POSTS_PATH.exists():
        df = pd.read_csv(DEPLOY_POSTS_PATH, compression="gzip")
        for lc in ("tags", "hashtags"):
            if lc in df.columns:
                df[lc] = df[lc].apply(lambda s: json.loads(s) if isinstance(s, str) and s.startswith("[") else [])
        return df
    raise FileNotFoundError(
        f"No processed YouTube dataset found at {PARQUET_PATH} or {DEPLOY_POSTS_PATH}."
    )


def get_real_planner() -> tuple[CampaignPlanner, pd.Timestamp]:
    global _PLANNER_INSTANCE, _AS_OF_DEFAULT
    if _PLANNER_INSTANCE is None or _AS_OF_DEFAULT is None:
        df = _load_history_df()
        unseen_ids: list[str] = []
        if UNSEEN_PATH.exists():
            try:
                u_data = json.loads(UNSEEN_PATH.read_text(encoding="utf-8"))
                unseen_ids = u_data.get("unseen_creator_ids", u_data) if isinstance(u_data, dict) else list(u_data)
            except Exception:
                pass
        ctx = PlannerContext(history_df=df, unseen_ids=unseen_ids)
        _PLANNER_INSTANCE = CampaignPlanner(ctx)
        # Default inference date = max published timestamp + 1s (uses full matured history)
        _AS_OF_DEFAULT = pd.to_datetime(ctx.history_df["published_at"], utc=True).max() + pd.Timedelta(seconds=1)
    return _PLANNER_INSTANCE, _AS_OF_DEFAULT


def _load_frozen_params() -> PlannerParams:
    if PARAMS_PATH.exists():
        try:
            cfg = json.loads(PARAMS_PATH.read_text(encoding="utf-8"))
            return PlannerParams(
                risk_lambda=float(cfg.get("risk_lambda", 0.15)),
                trend_beta=float(cfg.get("trend_beta", 0.10)),
                trust_threshold=float(cfg.get("trust_threshold", 0.35)),
            )
        except Exception:
            pass
    return PlannerParams()


def _to_plan_schema(
    raw_plan: dict[str, Any],
    *,
    plan_id: uuid.UUID,
    campaign_id: uuid.UUID,
    version: int,
    budget_inr: int,
    tracker: LLMUsageTracker,
    total_ms: int,
    plan_as_of_date: datetime | None = None,
) -> CampaignPlanSchema:
    selected = [
        PlannedCreatorSchema(
            creator_id=r["creator_id"],
            name=r["name"],
            handle=r["handle"],
            followers=int(r["followers"]),
            tier=r["tier"],
            posts=int(r["posts"]),
            unit_cost_inr=int(r["unit_cost_inr"]),
            cost=int(r["cost"]),
            expected_result=ExpectedResultSchema(**r["expected_result"]),
            risk=RiskAssessmentSchema(**r["risk"]),
            reasons=list(r["reasons"]),
            audit_flags=list(r["audit_flags"]),
        )
        for r in raw_plan["selected_creators"]
    ]
    rejected = [
        RejectedCandidateSchema(
            creator_id=r["creator_id"],
            name=r["name"],
            handle=r["handle"],
            followers=int(r["followers"]),
            tier=r["tier"],
            unit_cost_inr=int(r["unit_cost_inr"]),
            reason=str(r["reason"]),
            audit_flags=list(r.get("audit_flags", [])),
        )
        for r in raw_plan["rejected_candidates"]
    ]
    disagreements = [
        AgentDisagreementSchema(
            summary=str(d["summary"]),
            resolution=str(d.get("resolution_code", d.get("resolution", ""))),
            reason=str(d["reason"]),
            agents_involved=list(d.get("agents_involved", [])),
        )
        for d in raw_plan.get("agent_disagreements", [])
    ]
    ablations = {
        k: AgentAblationPlanSchema(**v)
        for k, v in raw_plan.get("plan_without_each_agent", {}).items()
    }
    cc = raw_plan["constraint_check"]
    constraint_check = ConstraintCheckSchema(
        all_satisfied=bool(cc["all_satisfied"]),
        budget_inr=int(cc["budget_inr"]),
        total_cost_inr=int(cc["total_cost_inr"]),
        remaining_budget_inr=int(cc["remaining_budget_inr"]),
        budget_utilization_pct=float(cc["budget_utilization_pct"]),
        rules=[ConstraintRuleCheckSchema(**rr) for rr in cc["rules"]],
    )

    disclaimer = (
        "Real ML + OR-Tools CP-SAT plan powered by trained YouTube Data API v3 models "
        "(Influencer Intel, Trend Scout, Campaign Auditor)."
    )
    if raw_plan.get("infeasibility_explanation"):
        disclaimer = f"INFEASIBLE: {raw_plan['infeasibility_explanation']}"

    lat_raw = raw_plan.get("latency_ms", {})
    return CampaignPlanSchema(
        plan_id=plan_id,
        campaign_id=campaign_id,
        version=version,
        status="draft",
        is_mock=False,
        llm_used=tracker.llm_used,
        plan_as_of_date=plan_as_of_date,
        disclaimer=disclaimer,
        budget_inr=int(budget_inr),
        total_cost_inr=int(raw_plan["totals"]["total_cost_inr"]),
        remaining_budget_inr=int(raw_plan["totals"]["remaining_budget_inr"]),
        expected_total=ExpectedResultSchema(**raw_plan["totals"]["expected_total"]),
        selected_creators=selected,
        rejected_candidates=rejected[:25],
        what_would_change_plan=list(raw_plan.get("what_would_change_plan", [])),
        agent_disagreements=disagreements,
        plan_without_each_agent=ablations,
        constraint_check=constraint_check,
        llm_cost=LLMCostSchema(**tracker.to_cost_dict()),
        latency=LatencyBreakdownSchema(
            total_ms=int(total_ms),
            agent_ms=dict(lat_raw.get("agent_ms", {})),
            llm_ms=int(tracker.llm_ms),
            optimizer_ms=int(lat_raw.get("optimizer_ms", 0)),
        ),
        similar_creators_risk_example=raw_plan.get("similar_creators_risk_example"),
        infeasibility_explanation=raw_plan.get("infeasibility_explanation"),
        created_at=datetime.now(UTC),
        approved_at=None,
    )


def _merge_overrides(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in updates.items():
        if v is None:
            continue
        if k in ("removed_creators", "avoid_terms") and isinstance(v, list):
            existing = list(merged.get(k, []))
            for item in v:
                s = str(item).strip()
                if s and s not in existing:
                    existing.append(s)
            merged[k] = existing
        else:
            merged[k] = v
    return merged


def run_real_planner(
    *,
    campaign: Campaign,
    db: Session,  # kept for interface parity
    settings: Settings,
    plan_id: uuid.UUID | None = None,
    plan_version: int = 1,
    message: str | None = None,
    previous_plan: dict | None = None,
    previous_overrides: dict[str, Any] | None = None,
    as_of_date: str | datetime | pd.Timestamp | None = None,
) -> RealPlanOutput:
    t0 = time.perf_counter()
    tracker = LLMUsageTracker()
    planner, default_as_of = get_real_planner()
    if as_of_date is not None:
        as_of_ts = pd.to_datetime(as_of_date, utc=True)
    elif previous_plan and previous_plan.get("plan_as_of_date"):
        as_of_ts = pd.to_datetime(previous_plan["plan_as_of_date"], utc=True)
    else:
        as_of_ts = default_as_of
    base_params = _load_frozen_params()

    # 1. Parse brief (Gemini + deterministic fallback)
    parsed = parse_brief(campaign.brief, tracker)
    overrides = dict(previous_overrides or {})
    if parsed.limits:
        for lk, lv in parsed.limits.items():
            overrides.setdefault(lk, lv)
    if parsed.avoid:
        overrides = _merge_overrides(overrides, {"avoid_terms": list(parsed.avoid)})

    known_ids = list(planner.ctx.channel_meta.keys())
    action = None
    if message is not None:
        action = classify_chat_action(message, known_ids, tracker)
        if action.action == "replan" and action.overrides:
            # Resolve shorthand IDs in removed_creators
            resolved_rem = []
            for raw_id in action.overrides.get("removed_creators", []):
                hit = next((c for c in known_ids if raw_id.lower() == c.lower() or raw_id.lower() in c.lower()), raw_id)
                resolved_rem.append(hit)
            ov = dict(action.overrides)
            if resolved_rem:
                ov["removed_creators"] = resolved_rem
            overrides = _merge_overrides(overrides, ov)

    eff_budget = int(overrides.get("budget_inr", campaign.budget_inr))
    eff_limits = PlanningLimits(
        budget_inr=max(5_000, eff_budget),
        min_creators=int(overrides.get("min_creators", settings.min_creators)),
        max_mega_creators=int(overrides.get("max_mega_creators", settings.max_mega_creators)),
        max_posts_per_creator=int(overrides.get("max_posts_per_creator", settings.max_posts_per_creator)),
        max_budget_share_per_creator=float(
            overrides.get("max_budget_share_per_creator", settings.max_budget_share_per_creator)
        ),
        mega_creator_threshold=int(settings.mega_creator_threshold),
    )
    eff_params = PlannerParams(
        risk_lambda=base_params.risk_lambda,
        trend_beta=base_params.trend_beta,
        trust_threshold=base_params.trust_threshold,
        brief_fit_threshold=base_params.brief_fit_threshold,
        avoid_terms=tuple(overrides.get("avoid_terms", ())),
        excluded_creator_ids=tuple(overrides.get("removed_creators", ())),
    )

    # 2. Run real planner ONLY when initial plan or replan action; reuse previous_plan for Q&A!
    need_solve = (previous_plan is None) or (action is not None and action.action == "replan")
    if not need_solve and previous_plan is not None:
        raw_plan = {
            "selected_creators": previous_plan.get("selected_creators", []),
            "rejected_candidates": previous_plan.get("rejected_candidates", []),
            "totals": {
                "total_cost_inr": previous_plan.get("total_cost_inr", 0),
                "remaining_budget_inr": previous_plan.get("remaining_budget_inr", 0),
                "total_posts": sum(int(r["posts"]) for r in previous_plan.get("selected_creators", [])),
                "selected_creator_count": len(previous_plan.get("selected_creators", [])),
                "expected_total": previous_plan.get("expected_total", {"metric": "views", "low": 0.0, "mid": 0.0, "high": 0.0}),
            },
            "constraint_check": previous_plan.get("constraint_check", {}),
            "agent_disagreements": previous_plan.get("agent_disagreements", []),
            "plan_without_each_agent": previous_plan.get("plan_without_each_agent", {}),
            "what_would_change_plan": previous_plan.get("what_would_change_plan", []),
            "similar_creators_risk_example": previous_plan.get("similar_creators_risk_example"),
            "infeasibility_explanation": previous_plan.get("infeasibility_explanation"),
            "latency_ms": {"agent_ms": {}, "optimizer_ms": 0},
        }
    else:
        raw_plan = planner.plan(
            campaign.brief,
            as_of_ts,
            params=eff_params,
            limits=eff_limits,
            include_ablations=True,
            include_perturbations=True,
        )

    # 3. Settle disagreements via Gemini (structured evidence ONLY + deterministic fallback)
    for d in raw_plan.get("agent_disagreements", []):
        res = resolve_disagreement(d, tracker)
        d["resolution_code"] = res["resolution_code"]
        d["resolution"] = res["resolution_code"]
        d["reason"] = res["reason"]

    resolved_pid = plan_id or uuid.uuid4()
    total_ms = int((time.perf_counter() - t0) * 1000)
    plan_schema = _to_plan_schema(
        raw_plan,
        plan_id=resolved_pid,
        campaign_id=campaign.id,
        version=plan_version,
        budget_inr=eff_budget,
        tracker=tracker,
        total_ms=total_ms,
        plan_as_of_date=as_of_ts.to_pydatetime(),
    )

    reply: str | None = None
    if message is not None and action is not None:
        computed: dict[str, Any] = {
            "plan_version": plan_version,
            "budget_inr": eff_budget,
            "total_cost_inr": raw_plan["totals"]["total_cost_inr"],
            "selected_count": raw_plan["totals"]["selected_creator_count"],
            "expected_mid": raw_plan["totals"]["expected_total"]["mid"],
            "all_satisfied": raw_plan["constraint_check"]["all_satisfied"],
            "infeasibility_explanation": raw_plan.get("infeasibility_explanation"),
            "active_overrides": overrides,
        }
        if action.action in ("why_not", "explain_creator") and action.creator_id:
            target = action.creator_id.lower()
            sel = next((r for r in raw_plan["selected_creators"] if target in r["creator_id"].lower() or target in r["name"].lower()), None)
            rej = next((r for r in raw_plan["rejected_candidates"] if target in r["creator_id"].lower() or target in r["name"].lower()), None)
            computed["is_selected"] = sel is not None
            computed["selected_creator"] = sel
            computed["rejected_creator"] = rej
        elif action.action == "risk_ranking":
            ranked = sorted(
                raw_plan["selected_creators"],
                key=lambda r: r["risk"]["score"],
                reverse=True,
            )[:5]
            computed["riskiest_creators"] = [
                {
                    "creator_id": r["creator_id"],
                    "risk_score": r["risk"]["score"],
                    "audit_flags": r["audit_flags"],
                }
                for r in ranked
            ]
        reply = narrate_chat_answer(message, action, computed, tracker)
        # Recompute final llm cost, llm_used, & latency including narration
        plan_schema.llm_cost = LLMCostSchema(**tracker.to_cost_dict())
        plan_schema.llm_used = tracker.llm_used
        plan_schema.latency.llm_ms = int(tracker.llm_ms)
        plan_schema.latency.total_ms = int((time.perf_counter() - t0) * 1000)

    return RealPlanOutput(
        plan=plan_schema,
        assistant_reply=reply,
        active_overrides=overrides,
    )
