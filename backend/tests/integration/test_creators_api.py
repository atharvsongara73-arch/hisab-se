"""Integration tests for GET /api/creators filtering, sorting, and pagination."""

import pytest


@pytest.mark.integration
def test_creators_filtering_and_pagination(api_client):
    resp = api_client.get("/api/creators?limit=10&offset=0")
    assert resp.status_code == 200
    data = resp.json()
    assert data["pagination"]["total"] == 60
    assert len(data["items"]) == 10
    assert data["pagination"]["has_more"] is True
    assert data["meta"]["contains_synthetic_data"] is True

    mega = api_client.get("/api/creators?tier=mega&limit=50")
    assert mega.status_code == 200
    mega_data = mega.json()
    assert mega_data["pagination"]["total"] == 12
    assert all(item["follower_tier"] == "mega" for item in mega_data["items"])
    assert all(item["cost_per_post_inr"] == 300_000 for item in mega_data["items"])
    assert all(item["follower_count"] >= 1_000_000 for item in mega_data["items"])

    sorted_asc = api_client.get("/api/creators?sort_by=cost_per_post_inr&sort_order=asc&limit=5")
    assert sorted_asc.status_code == 200
    costs = [i["cost_per_post_inr"] for i in sorted_asc.json()["items"]]
    assert costs == sorted(costs)
    assert costs[0] == 5_000
