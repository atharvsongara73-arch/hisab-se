"""Campaign creation and metadata Pydantic schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.schemas.plan import PlanningLimitsSchema


class CampaignCreateRequest(BaseModel):
    """Exact creation contract: {brief_text, budget} (budget defaults to server config)."""

    brief_text: str = Field(
        ...,
        min_length=10,
        max_length=4000,
        examples=[
            "Launch our AI noise-cancelling earbuds for Indian gamers and tech enthusiasts across YouTube."
        ],
    )
    budget: int | None = Field(
        default=None,
        gt=0,
        examples=[1000000],
        description="Optional positive integer INR budget; defaults to configured FIXED_BUDGET_INR.",
    )

    @field_validator("brief_text")
    @classmethod
    def strip_brief(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 10:
            raise ValueError("brief_text must contain at least 10 non-whitespace characters.")
        return cleaned


class CampaignResponse(BaseModel):
    """Campaign metadata returned by POST /api/campaigns and GET /api/campaigns/{id}."""

    id: uuid.UUID
    brief_text: str
    budget: int
    status: Literal["draft", "approved"]
    latest_plan_id: uuid.UUID | None = None
    approved_at: datetime | None = None
    planning_limits: PlanningLimitsSchema
    created_at: datetime
    updated_at: datetime
