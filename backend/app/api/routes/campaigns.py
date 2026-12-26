"""Campaign REST endpoints: create, plan, get, results, chat, approve."""

import uuid

from fastapi import APIRouter, Body, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings_dep
from app.core.config import Settings
from app.schemas.campaign import CampaignCreateRequest, CampaignResponse
from app.schemas.common import ErrorResponse
from app.schemas.plan import (
    ApproveResponse,
    CampaignPlanSchema,
    CampaignResultsPayload,
    ChatRequest,
    ChatResponse,
    PlanRequest,
)
from app.services.campaign_service import (
    approve_campaign_plan,
    create_campaign,
    generate_campaign_plan,
    get_campaign_or_404,
    get_campaign_results,
    handle_campaign_chat,
    to_campaign_response,
)

router = APIRouter(prefix="/api/campaigns", tags=["Campaigns"])


@router.post(
    "",
    response_model=CampaignResponse,
    status_code=status.HTTP_201_CREATED,
    responses={422: {"model": ErrorResponse}},
    summary="Create a new campaign brief",
)
def post_campaign(
    payload: CampaignCreateRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> CampaignResponse:
    """Accept {brief_text, budget?} and persist a draft campaign."""
    campaign = create_campaign(db, payload, settings)
    return to_campaign_response(campaign, settings)


@router.post(
    "/{campaign_id}/plan",
    response_model=CampaignPlanSchema,
    status_code=status.HTTP_200_OK,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Generate a campaign plan",
)
def post_campaign_plan(
    campaign_id: uuid.UUID,
    payload: PlanRequest | None = Body(default=None),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> CampaignPlanSchema:
    """Generate and persist a draft plan (optional body {as_of_date?}; defaults to dataset latest date)."""
    return generate_campaign_plan(
        db,
        campaign_id,
        settings,
        as_of_date=payload.as_of_date if payload is not None else None,
    )


@router.get(
    "/{campaign_id}",
    response_model=CampaignResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get campaign metadata and status",
)
def get_campaign(
    campaign_id: uuid.UUID,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> CampaignResponse:
    """Return campaign brief, budget, status (draft/approved), and active planning limits."""
    campaign = get_campaign_or_404(db, campaign_id)
    return to_campaign_response(campaign, settings)


@router.get(
    "/{campaign_id}/results",
    response_model=CampaignResultsPayload,
    responses={404: {"model": ErrorResponse}},
    summary="Get latest campaign plan and chat history",
)
def get_results(
    campaign_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> CampaignResultsPayload:
    """Return the latest persisted plan (with is_mock flag) and manager chat history."""
    return get_campaign_results(db, campaign_id)


@router.post(
    "/{campaign_id}/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}},
    summary="Send a manager follow-up message to update the plan",
)
def post_campaign_chat(
    campaign_id: uuid.UUID,
    payload: ChatRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> ChatResponse:
    """Persist chat turn and generate an updated draft plan via the configured planner."""
    return handle_campaign_chat(db, campaign_id, payload.message, settings)


@router.post(
    "/{campaign_id}/approve",
    response_model=ApproveResponse,
    status_code=status.HTTP_200_OK,
    responses={404: {"model": ErrorResponse}},
    summary="Approve the latest draft campaign plan",
)
def post_campaign_approve(
    campaign_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> ApproveResponse:
    """Mark the latest plan and campaign status as approved."""
    return approve_campaign_plan(db, campaign_id)
