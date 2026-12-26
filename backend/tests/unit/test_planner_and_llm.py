"""Tests for real OR-Tools CP-SAT planner, chat overrides, spending-plan helpers, and LLM grounding."""

from __future__ import annotations

import uuid
from unittest.mock import patch

import pandas as pd
import pytest

from app.core.config import get_settings
from app.core.pricing import is_mega_creator
from app.database.models import Campaign
from app.services.real_planner import get_real_planner, run_real_planner
from eval.run_spending_plan import _realized_views_next_28d
from planner.config import PlannerParams, PlanningLimits
from planner.engine import build_most_followed_baseline
from services.llm import (
    ChatAction,
    LLMUsageTracker,
    narrate_chat_answer,
    parse_brief,
    verify_numbers_grounded,
)


def test_realized_views_unpublished_and_tampered_earn_zero() -> None:
    future = {"c1": [1000.0, 2000.0], "c2": [5000.0, 6000.0, 7000.0]}
    alloc = {"c1": 3, "c2": 2}
    views, _, bought, pub = _realized_views_next_28d(future, alloc)
    assert bought == 5
    assert pub == 4
    assert views == pytest.approx(1000.0 + 2000.0 + 5000.0 + 6000.0)

    # Tampered creator earns 0 views even though posts were published
    v_zero, _, _, _ = _realized_views_next_28d(future, alloc, zero_out_creators={"c2"})
    assert v_zero == pytest.approx(3000.0)


def test_llm_never_supplies_ungrounded_numbers() -> None:
    computed = {
        "plan_version": 2,
        "budget_inr": 600000,
        "total_cost_inr": 580000,
        "selected_count": 5,
        "expected_mid": 125000.0,
        "all_satisfied": True,
    }
    ok, bad = verify_numbers_grounded("Updated plan v2 spends INR 580,000 across 5 creators.", computed)
    assert ok is True and bad == []

    ok_bad, bad_nums = verify_numbers_grounded("Expected views jumped to 999,999 with 42% lift!", computed)
    assert ok_bad is False and 999999.0 in bad_nums

    # Force Gemini mock returning hallucinated number twice -> must fall back to grounded template!
    tracker = LLMUsageTracker()
    action = ChatAction(action="replan", overrides={"budget_inr": 600000})
    with patch("services.llm._call_gemini_cached", return_value="Your plan now guarantees 777,777 views and costs INR 580,000!"):
        reply = narrate_chat_answer("Cut budget to 6 lakh", action, computed, tracker)
    assert "777,777" not in reply
    assert "580,000" in reply
    ok_final, _ = verify_numbers_grounded(reply, computed)
    assert ok_final is True


def test_parse_brief_deterministic_audience_only_when_stated() -> None:
    tracker = LLMUsageTracker()
    with patch("services.llm._call_gemini_cached", return_value=None):
        p1 = parse_brief("Launch smartphone camera review campaign avoid gambling no 1M creators", tracker)
        assert p1.audience is None
        assert "gambling" in p1.avoid
        assert p1.limits.get("max_mega_creators") == 0

        p2 = parse_brief("BGMI gaming tournament for Indian youth max posts per creator = 2", tracker)
        assert p2.audience is not None and "youth" in p2.audience
        assert p2.limits.get("max_posts_per_creator") == 2


def test_real_planner_constraints_random_briefs_and_budgets() -> None:
    planner, as_of = get_real_planner()
    cases = [
        ("smartphone camera battery review unboxing india", 1_000_000, 4, 2, 3, 0.35),
        ("bgmi gta minecraft free fire gameplay india", 600_000, 4, 1, 2, 0.35),
        ("gaming laptop pc review tech esports", 400_000, 4, 0, 3, 0.35),
        ("review phone gaming", 1_500_000, 4, 2, 3, 0.35),
    ]
    for brief, budget, min_c, max_mega, max_p, share in cases:
        limits = PlanningLimits(
            budget_inr=budget,
            min_creators=min_c,
            max_mega_creators=max_mega,
            max_posts_per_creator=max_p,
            max_budget_share_per_creator=share,
        )
        res = planner.plan(brief, as_of, limits=limits, include_ablations=False, include_perturbations=False)
        if not res["feasible"]:
            assert res["infeasibility_explanation"]
            continue
        assert res["constraint_check"]["all_satisfied"] is True
        sel = res["selected_creators"]
        assert len(sel) >= min_c
        assert sum(c["cost"] for c in sel) <= budget
        assert sum(1 for c in sel if is_mega_creator(c["followers"])) <= max_mega
        assert all(1 <= c["posts"] <= max_p for c in sel)
        assert all(c["cost"] <= int(budget * share) for c in sel)


def test_chat_replan_budget_600k_limit_remove_why_not_and_risk_ranking() -> None:
    settings = get_settings().model_copy(update={"planner_mode": "real"})
    camp = Campaign(
        id=uuid.uuid4(),
        name="Gaming & Phone Test",
        brief="bgmi gta minecraft free fire gaming smartphone camera review india",
        target_topics=[],
        target_categories=[],
        keywords=[],
        objective="balanced",
        budget_inr=1_000_000,
        status="draft",
    )

    with patch("services.llm._call_gemini_cached", return_value=None):
        p1 = run_real_planner(campaign=camp, db=None, settings=settings, plan_version=1)
        assert p1.plan.is_mock is False
        assert p1.plan.constraint_check.all_satisfied is True
        assert p1.plan.budget_inr == 1_000_000
        assert p1.plan.selected_creators

        # 1. Cut budget to Rs 6,00,000
        c1 = run_real_planner(
            campaign=camp,
            db=None,
            settings=settings,
            plan_version=2,
            message="Cut the budget to Rs 6,00,000",
            previous_plan=p1.plan.model_dump(mode="json"),
            previous_overrides=p1.active_overrides,
        )
        assert c1.plan.budget_inr == 600_000
        assert c1.plan.total_cost_inr <= 600_000
        assert c1.plan.constraint_check.all_satisfied is True
        assert c1.assistant_reply is not None

        # 2. Max posts per creator = 2
        c2 = run_real_planner(
            campaign=camp,
            db=None,
            settings=settings,
            plan_version=3,
            message="Max posts per creator = 2",
            previous_plan=c1.plan.model_dump(mode="json"),
            previous_overrides=c1.active_overrides,
        )
        assert all(cr.posts <= 2 for cr in c2.plan.selected_creators)
        assert c2.plan.total_cost_inr <= 600_000
        assert c2.plan.constraint_check.all_satisfied is True

        # 3. Remove creator Y
        victim = c2.plan.selected_creators[0].creator_id
        c3 = run_real_planner(
            campaign=camp,
            db=None,
            settings=settings,
            plan_version=4,
            message=f"Remove creator {victim}",
            previous_plan=c2.plan.model_dump(mode="json"),
            previous_overrides=c2.active_overrides,
        )
        assert victim not in {cr.creator_id for cr in c3.plan.selected_creators}

        # 4. Why not creator X?
        c4 = run_real_planner(
            campaign=camp,
            db=None,
            settings=settings,
            plan_version=5,
            message=f"Why not creator {victim}?",
            previous_plan=c3.plan.model_dump(mode="json"),
            previous_overrides=c3.active_overrides,
        )
        assert c4.assistant_reply and victim in c4.assistant_reply

        # 5. Which creators are riskiest?
        c5 = run_real_planner(
            campaign=camp,
            db=None,
            settings=settings,
            plan_version=6,
            message="Which creators are riskiest?",
            previous_plan=c4.plan.model_dump(mode="json"),
            previous_overrides=c4.active_overrides,
        )
        assert c5.assistant_reply and ("risk" in c5.assistant_reply.lower())


def test_most_followed_baseline_respects_caps() -> None:
    pool = [
        {"creator_id": f"m{i}", "followers": 2_000_000 - i * 100_000, "unit_cost_inr": 300_000, "is_mega": True}
        for i in range(4)
    ] + [
        {"creator_id": f"k{i}", "followers": 500_000 - i * 10_000, "unit_cost_inr": 120_000, "is_mega": False}
        for i in range(5)
    ]
    limits = PlanningLimits(budget_inr=1_000_000, max_mega_creators=2, max_posts_per_creator=3, max_budget_share_per_creator=0.35)
    alloc = build_most_followed_baseline(pool, limits)
    assert sum(1 for k in alloc if k.startswith("m")) <= 2
    assert all(v * (300_000 if k.startswith("m") else 120_000) <= 350_000 for k, v in alloc.items())
    assert sum(v * (300_000 if k.startswith("m") else 120_000) for k, v in alloc.items()) <= 1_000_000


def test_interactive_llm_timeout_and_5xx_fall_back_immediately(tmp_path, monkeypatch) -> None:
    import httpx
    from services.llm import _call_gemini_cached

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-test-key-never-sent")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "12")
    monkeypatch.setenv("LLM_MAX_RETRIES", "1")

    # 1. Timeout must fall back immediately (1 call, zero retries) and mark llm_used=False
    call_count_t = 0

    def _timeout_post(self, *args, **kwargs):
        nonlocal call_count_t
        call_count_t += 1
        raise httpx.ReadTimeout("simulated timeout")

    t_timeout = LLMUsageTracker()
    with patch.object(httpx.Client, "post", _timeout_post):
        out1 = _call_gemini_cached("prompt timeout", job="parse_brief", tracker=t_timeout, cache_dir=tmp_path / "c1")
        # Subsequent call in same turn must short-circuit with zero HTTP requests
        out2 = _call_gemini_cached("prompt second", job="narrate_chat", tracker=t_timeout, cache_dir=tmp_path / "c1")
    assert out1 is None and out2 is None
    assert call_count_t == 1
    assert t_timeout.fell_back is True
    assert t_timeout.llm_used is False
    assert t_timeout.to_cost_dict()["llm_used"] is False

    # 2. HTTP 503 must fall back immediately (1 call, zero retries) and mark llm_used=False
    call_count_5xx = 0

    def _503_post(self, *args, **kwargs):
        nonlocal call_count_5xx
        call_count_5xx += 1
        return httpx.Response(503, json={"error": {"message": "unavailable"}})

    t_503 = LLMUsageTracker()
    with patch.object(httpx.Client, "post", _503_post):
        out3 = _call_gemini_cached("prompt 503", job="classify_chat", tracker=t_503, cache_dir=tmp_path / "c2")
    assert out3 is None
    assert call_count_5xx == 1
    assert t_503.fell_back is True
    assert t_503.llm_used is False


def test_real_planner_echoes_default_and_explicit_plan_as_of_date() -> None:
    settings = get_settings().model_copy(update={"planner_mode": "real"})
    camp = Campaign(
        id=uuid.uuid4(),
        name="As-Of Date Test",
        brief="gaming and technology reviews laptop smartphone india",
        target_topics=[],
        target_categories=[],
        keywords=[],
        objective="balanced",
        budget_inr=1_000_000,
        status="draft",
    )
    _, default_as_of = get_real_planner()
    with patch("services.llm._call_gemini_cached", return_value=None):
        p_def = run_real_planner(campaign=camp, db=None, settings=settings, plan_version=1)
        assert p_def.plan.plan_as_of_date is not None
        assert abs((pd.to_datetime(p_def.plan.plan_as_of_date, utc=True) - default_as_of).total_seconds()) < 2.0
        assert p_def.plan.llm_used is False

        explicit_dt = "2026-08-19T23:53:33+00:00"
        p_exp = run_real_planner(campaign=camp, db=None, settings=settings, plan_version=2, as_of_date=explicit_dt)
        assert pd.to_datetime(p_exp.plan.plan_as_of_date, utc=True) == pd.to_datetime(explicit_dt, utc=True)


def test_llm_baseline_parallel_cache_atomic(tmp_path) -> None:
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    from eval.llm_baseline import _call_gemini_with_retry_and_cache

    def _fake_post(self, *args, **kwargs):
        return httpx.Response(
            200,
            json={
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": '{"y_low": -0.5, "y_mid": 0.1, "y_high": 0.6}'}]}],
                "usage": {"total_input_tokens": 50, "total_output_tokens": 20, "total_thought_tokens": 10},
            },
            request=httpx.Request("POST", "https://generativelanguage.googleapis.com/v1/interactions"),
        )

    cache_dir = tmp_path / "llm_base_cache"
    with patch.object(httpx.Client, "post", _fake_post), httpx.Client(timeout=5.0) as client:
        with ThreadPoolExecutor(max_workers=8) as ex:
            results = list(
                ex.map(
                    lambda i: _call_gemini_with_retry_and_cache(
                        client,
                        api_key="dummy-key",
                        model_name="gemini-3.8-flash",
                        prompt=f"prompt-{i % 4}",
                        thinking_level="default",
                        max_output_tokens=2048,
                        cache_dir=cache_dir,
                        max_retries=2,
                    ),
                    range(16),
                )
            )
    assert len(results) == 16
    assert all(r["thought_tokens"] == 10 for r in results)
    # Only 4 unique prompts -> 4 cache JSON files and zero lingering .tmp files
    files = list(cache_dir.iterdir())
    assert len([f for f in files if f.suffix == ".json"]) == 4
    assert len([f for f in files if f.suffix == ".tmp"]) == 0


