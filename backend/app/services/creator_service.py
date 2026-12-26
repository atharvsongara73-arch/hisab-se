"""Creator query, filtering, aggregation, and pagination service."""

from __future__ import annotations

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.database.models import Creator, HistoricalPost
from app.schemas.common import PaginationMeta
from app.schemas.creator import CreatorListMeta, CreatorListResponse, CreatorSummary


def list_creators(
    db: Session,
    *,
    tier: str | None = None,
    category: str | None = None,
    platform: str | None = None,
    min_followers: int | None = None,
    max_followers: int | None = None,
    search: str | None = None,
    sort_by: str = "follower_count",
    sort_order: str = "desc",
    limit: int = 50,
    offset: int = 0,
) -> CreatorListResponse:
    """Query creators with historical engagement aggregates, filtering, and pagination."""
    stats_subq = (
        select(
            HistoricalPost.creator_id.label("creator_id"),
            func.count(HistoricalPost.id).label("post_count_history"),
            func.avg(HistoricalPost.views).label("avg_views"),
            func.avg(HistoricalPost.engagement_rate).label("avg_engagement_rate"),
        )
        .group_by(HistoricalPost.creator_id)
        .subquery()
    )

    post_count_col = func.coalesce(stats_subq.c.post_count_history, 0)
    avg_views_col = func.coalesce(stats_subq.c.avg_views, 0.0)
    avg_er_col = func.coalesce(stats_subq.c.avg_engagement_rate, 0.0)

    filters = []
    if tier:
        filters.append(Creator.follower_tier == tier.lower())
    if category:
        filters.append(Creator.primary_category == category.lower())
    if platform:
        filters.append(Creator.platform == platform.lower())
    if min_followers is not None:
        filters.append(Creator.follower_count >= min_followers)
    if max_followers is not None:
        filters.append(Creator.follower_count <= max_followers)
    if search:
        pattern = f"%{search.strip()}%"
        filters.append(
            or_(
                Creator.handle.ilike(pattern),
                Creator.display_name.ilike(pattern),
                Creator.primary_category.ilike(pattern),
            )
        )

    count_stmt = select(func.count(Creator.id))
    if filters:
        count_stmt = count_stmt.where(*filters)
    total = int(db.scalar(count_stmt) or 0)

    sort_map = {
        "follower_count": Creator.follower_count,
        "cost_per_post_inr": Creator.cost_per_post_inr,
        "avg_engagement_rate": avg_er_col,
        "avg_views": avg_views_col,
    }
    sort_col = sort_map.get(sort_by, Creator.follower_count)
    order_expr = sort_col.asc() if sort_order.lower() == "asc" else sort_col.desc()

    stmt = (
        select(
            Creator,
            post_count_col.label("post_count_history"),
            avg_views_col.label("avg_views"),
            avg_er_col.label("avg_engagement_rate"),
        )
        .outerjoin(stats_subq, Creator.id == stats_subq.c.creator_id)
    )
    if filters:
        stmt = stmt.where(*filters)
    stmt = stmt.order_by(order_expr, Creator.handle.asc()).limit(limit).offset(offset)

    rows = db.execute(stmt).all()
    items = [
        CreatorSummary(
            id=creator.id,
            handle=creator.handle,
            display_name=creator.display_name,
            platform=creator.platform,
            primary_category=creator.primary_category,
            secondary_categories=list(creator.secondary_categories or []),
            language=creator.language,
            region=creator.region,
            follower_count=creator.follower_count,
            follower_tier=creator.follower_tier,
            cost_per_post_inr=creator.cost_per_post_inr,
            account_age_months=creator.account_age_months,
            post_count_history=int(post_cnt),
            avg_views=round(float(avg_v), 2),
            avg_engagement_rate=round(float(avg_er), 5),
            is_synthetic=creator.is_synthetic,
            data_source=creator.data_source,
        )
        for creator, post_cnt, avg_v, avg_er in rows
    ]

    any_synthetic = any(item.is_synthetic for item in items)
    return CreatorListResponse(
        items=items,
        pagination=PaginationMeta(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        ),
        meta=CreatorListMeta(contains_synthetic_data=any_synthetic),
    )
