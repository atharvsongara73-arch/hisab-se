"""End-to-end integration tests for all 8 skeleton endpoints (mock planner stub, chat, approve)."""

import uuid

import pytest


@pytest.mark.integration
def test_full_campaign_stub_lifecycle(api_client):
    # Force planner_mode=mock_stub for the legacy stub contract test (real planner has dedicated tests)
    from app.api.deps import get_settings_dep
    from app.core.config import get_settings

    target_app = api_client.app
    target_app.dependency_overrides[get_settings_dep] = lambda: get_settings().model_copy(
        update={"planner_mode": "mock_stub"}
    )
    try:
        _run_stub_lifecycle(api_client)
    finally:
        target_app.dependency_overrides.pop(get_settings_dep, None)


def _run_stub_lifecycle(api_client):
    # 1. Create campaign with {brief_text, budget}
    create_resp = api_client.post(
        "/api/campaigns",
        json={
            "brief_text": "Launch our AI noise-cancelling earbuds for Indian gamers and tech reviewers.",
            "budget": 1_000_000,
        },
    )
    assert create_resp.status_code == 201
    camp = create_resp.json()
    campaign_id = camp["id"]
    assert camp["budget"] == 1_000_000
    assert camp["status"] == "draft"
    assert camp["latest_plan_id"] is None
    assert camp["planning_limits"]["max_mega_creators"] == 2

    # Results / chat / approve before /plan -> 404 PLAN_NOT_FOUND
    for method, suffix, body in [
        ("get", "/results", None),
        ("post", "/chat", {"message": "Avoid 1M+ creators"}),
        ("post", "/approve", None),
    ]:
        kwargs = {"json": body} if body is not None else {}
        resp = getattr(api_client, method)(f"/api/campaigns/{campaign_id}{suffix}", **kwargs)
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "PLAN_NOT_FOUND"

    # 2. Generate MOCK plan
    plan_resp = api_client.post(f"/api/campaigns/{campaign_id}/plan")
    assert plan_resp.status_code == 200
    plan = plan_resp.json()
    assert plan["is_mock"] is True
    assert plan["status"] == "draft"
    assert plan["version"] == 1
    assert plan["constraint_check"]["all_satisfied"] is True
    assert len(plan["selected_creators"]) >= 4
    assert len(plan["rejected_candidates"]) >= 1
    assert len(plan["what_would_change_plan"]) >= 1
    assert len(plan["agent_disagreements"]) >= 1
    assert set(plan["plan_without_each_agent"].keys()) == {
        "trend_scout",
        "influencer_intel",
        "campaign_auditor",
    }
    assert "total_cost_usd" in plan["llm_cost"]
    assert "total_ms" in plan["latency"]

    for creator in plan["selected_creators"]:
        for key in ("name", "followers", "tier", "posts", "cost", "expected_result", "risk", "reasons", "audit_flags"):
            assert key in creator
        assert creator["expected_result"]["low"] <= creator["expected_result"]["mid"] <= creator["expected_result"]["high"]
        assert creator["cost"] <= 350_000
        assert 1 <= creator["posts"] <= 3

    # 3. Get campaign results
    res_resp = api_client.get(f"/api/campaigns/{campaign_id}/results")
    assert res_resp.status_code == 200
    results = res_resp.json()
    assert results["is_mock"] is True
    assert results["plan"]["plan_id"] == plan["plan_id"]
    assert results["chat_history"] == []

    # 4. Chat updates plan (version -> 2, avoids 1M+ creators)
    chat_resp = api_client.post(
        f"/api/campaigns/{campaign_id}/chat",
        json={"message": "Avoid 1M+ creators and prefer smaller mid-tier reviewers."},
    )
    assert chat_resp.status_code == 200
    chat = chat_resp.json()
    assert chat["is_mock"] is True
    assert chat["plan_version"] == 2
    assert chat["status"] == "draft"
    assert len(chat["chat_history"]) == 2
    assert all(c["followers"] < 1_000_000 for c in chat["plan"]["selected_creators"])
    assert chat["plan"]["constraint_check"]["all_satisfied"] is True

    # 5. Approve plan -> status becomes approved
    approve_resp = api_client.post(f"/api/campaigns/{campaign_id}/approve")
    assert approve_resp.status_code == 200
    approved = approve_resp.json()
    assert approved["status"] == "approved"
    assert approved["approved_at"] is not None
    assert approved["plan"]["status"] == "approved"

    # Idempotent re-approve
    approve_again = api_client.post(f"/api/campaigns/{campaign_id}/approve")
    assert approve_again.status_code == 200
    assert approve_again.json()["approved_at"] == approved["approved_at"]

    # Confirm GET /api/campaigns/{id} reflects approved status
    get_camp = api_client.get(f"/api/campaigns/{campaign_id}")
    assert get_camp.status_code == 200
    assert get_camp.json()["status"] == "approved"
    assert get_camp.json()["approved_at"] is not None


@pytest.mark.integration
def test_error_envelopes_for_missing_and_invalid_inputs(api_client):
    missing_id = str(uuid.uuid4())
    r_404 = api_client.get(f"/api/campaigns/{missing_id}")
    assert r_404.status_code == 404
    assert r_404.json()["error"]["code"] == "CAMPAIGN_NOT_FOUND"
    assert r_404.json()["error"]["request_id"] is not None

    r_422 = api_client.post("/api/campaigns", json={"brief_text": "short"})
    assert r_422.status_code == 422
    assert r_422.json()["error"]["code"] == "VALIDATION_ERROR"
