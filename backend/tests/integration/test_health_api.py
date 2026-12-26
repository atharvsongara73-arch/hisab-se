"""Integration tests for GET /api/health, OpenAPI docs, CORS (default 5173), and X-Request-ID."""

import pytest


@pytest.mark.integration
def test_health_and_docs(api_client):
    resp = api_client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"

    body = resp.json()
    assert body["status"] == "ok"
    assert body["planner_mode"] == "mock_stub"
    assert body["is_mock_planner"] is True
    assert body["database"]["status"] == "connected"
    assert body["database"]["dialect"] == "sqlite"
    assert body["dataset"]["creators_count"] == 60
    assert body["planning_limits"]["default_budget_inr"] == 1_000_000
    assert body["planning_limits"]["max_posts_per_creator"] == 3
    assert body["planning_limits"]["max_budget_share_per_creator"] == 0.35
    assert body["planning_limits"]["min_creators"] == 4
    assert body["planning_limits"]["max_mega_creators"] == 2

    docs = api_client.get("/docs")
    assert docs.status_code == 200

    openapi = api_client.get("/openapi.json")
    assert openapi.status_code == 200
    paths = openapi.json()["paths"]
    for required in (
        "/api/campaigns",
        "/api/campaigns/{campaign_id}/plan",
        "/api/campaigns/{campaign_id}",
        "/api/campaigns/{campaign_id}/results",
        "/api/campaigns/{campaign_id}/chat",
        "/api/campaigns/{campaign_id}/approve",
        "/api/creators",
        "/api/health",
    ):
        assert required in paths
