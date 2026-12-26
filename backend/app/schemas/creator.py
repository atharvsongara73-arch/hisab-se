"""Creator endpoint response schemas."""

import uuid

from pydantic import BaseModel, ConfigDict

from app.schemas.common import PaginationMeta


class CreatorSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    handle: str
    display_name: str
    platform: str
    primary_category: str
    secondary_categories: list[str]
    language: str
    region: str
    follower_count: int
    follower_tier: str
    cost_per_post_inr: int
    account_age_months: float
    post_count_history: int = 0
    avg_views: float = 0.0
    avg_engagement_rate: float = 0.0
    is_synthetic: bool
    data_source: str


class CreatorListMeta(BaseModel):
    contains_synthetic_data: bool


class CreatorListResponse(BaseModel):
    items: list[CreatorSummary]
    pagination: PaginationMeta
    meta: CreatorListMeta
