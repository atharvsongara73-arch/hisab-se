"""Creators directory endpoint: GET /api/creators."""

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.schemas.creator import CreatorListResponse
from app.services.creator_service import list_creators

router = APIRouter(tags=["Creators"])


@router.get("/api/creators", response_model=CreatorListResponse, summary="List creators")
def get_creators(
    tier: Literal["nano", "micro", "mid", "macro", "mega"] | None = Query(default=None),
    category: str | None = Query(default=None, max_length=64),
    platform: str | None = Query(default=None, max_length=32),
    min_followers: int | None = Query(default=None, ge=0),
    max_followers: int | None = Query(default=None, ge=0),
    search: str | None = Query(default=None, max_length=100),
    sort_by: Literal[
        "follower_count", "cost_per_post_inr", "avg_engagement_rate", "avg_views"
    ] = Query(default="follower_count"),
    sort_order: Literal["asc", "desc"] = Query(default="desc"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> CreatorListResponse:
    """Return paginated, filterable creators with deterministic rate-card costs and history stats."""
    return list_creators(
        db,
        tier=tier,
        category=category,
        platform=platform,
        min_followers=min_followers,
        max_followers=max_followers,
        search=search,
        sort_by=sort_by,
        sort_order=sort_order,
        limit=limit,
        offset=offset,
    )
