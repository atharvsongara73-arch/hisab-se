"""Synchronous campaign CRUD, stub planning, chat update, and approval service."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.constants import CampaignObjective, CampaignStatus
from app.core.exceptions import NotFoundError
from app.database.models import Campaign, CampaignChatMessage, CampaignPlan
from app.schemas.campaign import CampaignCreateRequest, CampaignResponse
from app.schemas.plan import (
    ApproveResponse,
    CampaignPlanSchema,
    CampaignResultsPayload,
    ChatMessageSchema,
    ChatResponse,
    PlanningLimitsSchema,
)
from app.services.planner_stub import run_planner_stub
from app.services.real_planner import run_real_planner


def build_planning_limits(settings: Settings) -> PlanningLimitsSchema:
    """Expose active server-configured planning limits."""
    return PlanningLimitsSchema(
        default_budget_inr=settings.fixed_budget_inr,
        max_posts_per_creator=settings.max_posts_per_creator,
        max_budget_share_per_creator=settings.max_budget_share_per_creator,
        min_creators=settings.min_creators,
        max_mega_creators=settings.max_mega_creators,
        mega_creator_threshold=settings.mega_creator_threshold,
    )


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def _normalize_campaign_status(raw: str) -> str:
    return "approved" if raw == CampaignStatus.APPROVED.value else "draft"


def to_campaign_response(campaign: Campaign, settings: Settings) -> CampaignResponse:
    return CampaignResponse(
        id=campaign.id,
        brief_text=campaign.brief,
        budget=campaign.budget_inr,
        status=_normalize_campaign_status(campaign.status),
        latest_plan_id=campaign.latest_run_id,
        approved_at=_ensure_utc(campaign.approved_at),
        planning_limits=build_planning_limits(settings),
        created_at=_ensure_utc(campaign.created_at),
        updated_at=_ensure_utc(campaign.updated_at),
    )


def create_campaign(
    db: Session,
    payload: CampaignCreateRequest,
    settings: Settings,
) -> Campaign:
    """Create a new draft campaign from {brief_text, budget?} using configured defaults."""
    brief = payload.brief_text.strip()
    derived_name = brief[:120].strip()
    budget = int(payload.budget) if payload.budget is not None else settings.fixed_budget_inr

    campaign = Campaign(
        name=derived_name,
        brief=brief,
        target_topics=[],
        target_categories=[],
        keywords=[],
        objective=CampaignObjective.BALANCED.value,
        budget_inr=budget,
        start_date=(datetime.now(UTC) + timedelta(days=7)).date(),
        duration_weeks=4,
        status=CampaignStatus.DRAFT.value,
    )
    db.add(campaign)
    db.commit()
    db.refresh(campaign)
    return campaign


def get_campaign_or_404(db: Session, campaign_id: uuid.UUID) -> Campaign:
    campaign = db.get(Campaign, campaign_id)
    if campaign is None:
        raise NotFoundError(
            code="CAMPAIGN_NOT_FOUND",
            message=f"Campaign '{campaign_id}' was not found.",
        )
    return campaign


def _get_latest_plan_or_404(db: Session, campaign: Campaign) -> CampaignPlan:
    plan_row: CampaignPlan | None = None
    if campaign.latest_run_id is not None:
        plan_row = db.scalar(
            select(CampaignPlan).where(
                CampaignPlan.id == campaign.latest_run_id,
                CampaignPlan.campaign_id == campaign.id,
            )
        )
    if plan_row is None:
        plan_row = db.scalar(
            select(CampaignPlan)
            .where(CampaignPlan.campaign_id == campaign.id)
            .order_by(CampaignPlan.version.desc())
            .limit(1)
        )
    if plan_row is None:
        raise NotFoundError(
            code="PLAN_NOT_FOUND",
            message=(
                f"No plan exists yet for campaign '{campaign.id}'. "
                f"Call POST /api/campaigns/{campaign.id}/plan first."
            ),
        )
    return plan_row


def _get_chat_history(db: Session, campaign_id: uuid.UUID) -> list[ChatMessageSchema]:
    rows = db.scalars(
        select(CampaignChatMessage)
        .where(CampaignChatMessage.campaign_id == campaign_id)
        .order_by(CampaignChatMessage.created_at.asc())
    ).all()
    return [
        ChatMessageSchema(
            id=r.id,
            role=r.role,
            message=r.message,
            is_mock=r.is_mock,
            plan_id=r.plan_id,
            created_at=r.created_at,
        )
        for r in rows
    ]


def _next_plan_version(db: Session, campaign_id: uuid.UUID) -> int:
    current = db.scalar(
        select(func.max(CampaignPlan.version)).where(CampaignPlan.campaign_id == campaign_id)
    )
    return int(current or 0) + 1


def generate_campaign_plan(
    db: Session,
    campaign_id: uuid.UUID,
    settings: Settings,
    as_of_date: datetime | None = None,
) -> CampaignPlanSchema:
    """Generate and persist a draft campaign plan using the real planner (or stub if configured)."""
    campaign = get_campaign_or_404(db, campaign_id)
    version = _next_plan_version(db, campaign.id)
    new_plan_id = uuid.uuid4()

    if settings.planner_mode == "mock_stub":
        out = run_planner_stub(
            campaign=campaign,
            db=db,
            settings=settings,
            plan_id=new_plan_id,
            plan_version=version,
        )
        plan_json = out.plan.model_dump(mode="json")
    else:
        out = run_real_planner(
            campaign=campaign,
            db=db,
            settings=settings,
            plan_id=new_plan_id,
            plan_version=version,
            as_of_date=as_of_date,
        )
        plan_json = out.plan.model_dump(mode="json")
        plan_json["_active_overrides"] = out.active_overrides or {}

    plan_row = CampaignPlan(
        id=new_plan_id,
        campaign_id=campaign.id,
        version=version,
        status="draft",
        is_mock=out.plan.is_mock,
        trigger="plan",
        plan_payload=plan_json,
        llm_cost_usd=out.plan.llm_cost.total_cost_usd,
        latency_ms=out.plan.latency.total_ms,
        approved_at=None,
    )
    db.add(plan_row)
    campaign.latest_run_id = new_plan_id
    campaign.status = CampaignStatus.DRAFT.value
    campaign.approved_at = None
    db.commit()
    return out.plan


def get_campaign_results(
    db: Session,
    campaign_id: uuid.UUID,
) -> CampaignResultsPayload:
    """Return latest persisted plan plus chat history for a campaign."""
    campaign = get_campaign_or_404(db, campaign_id)
    plan_row = _get_latest_plan_or_404(db, campaign)
    plan = CampaignPlanSchema.model_validate(plan_row.plan_payload)
    history = _get_chat_history(db, campaign.id)
    return CampaignResultsPayload(
        campaign_id=campaign.id,
        brief_text=campaign.brief,
        budget=campaign.budget_inr,
        status=_normalize_campaign_status(plan_row.status),
        is_mock=plan.is_mock,
        plan=plan,
        chat_history=history,
    )


def handle_campaign_chat(
    db: Session,
    campaign_id: uuid.UUID,
    message: str,
    settings: Settings,
) -> ChatResponse:
    """Persist manager message, invoke real planner (or stub), and return updated state."""
    campaign = get_campaign_or_404(db, campaign_id)
    prev_row = _get_latest_plan_or_404(db, campaign)
    cleaned_msg = message.strip()

    new_plan_id = uuid.uuid4()
    new_version = _next_plan_version(db, campaign.id)

    if settings.planner_mode == "mock_stub":
        out = run_planner_stub(
            campaign=campaign,
            db=db,
            settings=settings,
            plan_id=new_plan_id,
            plan_version=new_version,
            message=cleaned_msg,
            previous_plan=prev_row.plan_payload,
        )
        plan_json = out.plan.model_dump(mode="json")
        reply_text = out.assistant_reply or "MOCK REPLY (is_mock=true): Plan refreshed."
    else:
        prev_overrides = (prev_row.plan_payload or {}).get("_active_overrides") or {}
        out = run_real_planner(
            campaign=campaign,
            db=db,
            settings=settings,
            plan_id=new_plan_id,
            plan_version=new_version,
            message=cleaned_msg,
            previous_plan=prev_row.plan_payload,
            previous_overrides=prev_overrides,
        )
        plan_json = out.plan.model_dump(mode="json")
        plan_json["_active_overrides"] = out.active_overrides or {}
        reply_text = out.assistant_reply or "Plan updated."

    user_turn = CampaignChatMessage(
        campaign_id=campaign.id,
        plan_id=prev_row.id,
        role="user",
        message=cleaned_msg,
        is_mock=out.plan.is_mock,
    )
    db.add(user_turn)

    plan_row = CampaignPlan(
        id=new_plan_id,
        campaign_id=campaign.id,
        version=new_version,
        status="draft",
        is_mock=out.plan.is_mock,
        trigger="chat",
        plan_payload=plan_json,
        llm_cost_usd=out.plan.llm_cost.total_cost_usd,
        latency_ms=out.plan.latency.total_ms,
        approved_at=None,
    )
    db.add(plan_row)
    db.flush()

    assistant_turn = CampaignChatMessage(
        campaign_id=campaign.id,
        plan_id=new_plan_id,
        role="assistant",
        message=reply_text,
        is_mock=out.plan.is_mock,
    )
    db.add(assistant_turn)

    campaign.latest_run_id = new_plan_id
    campaign.status = CampaignStatus.DRAFT.value
    campaign.approved_at = None
    db.commit()

    history = _get_chat_history(db, campaign.id)
    return ChatResponse(
        campaign_id=campaign.id,
        plan_id=new_plan_id,
        plan_version=new_version,
        status="draft",
        is_mock=out.plan.is_mock,
        llm_used=out.plan.llm_used,
        reply=reply_text,
        plan=out.plan,
        chat_history=history,
    )


def approve_campaign_plan(
    db: Session,
    campaign_id: uuid.UUID,
) -> ApproveResponse:
    """Transition the latest campaign plan and campaign status from draft to approved."""
    campaign = get_campaign_or_404(db, campaign_id)
    plan_row = _get_latest_plan_or_404(db, campaign)

    if plan_row.status == "approved" and plan_row.approved_at is not None:
        approved_at = _ensure_utc(plan_row.approved_at)
        plan = CampaignPlanSchema.model_validate(plan_row.plan_payload)
        return ApproveResponse(
            campaign_id=campaign.id,
            plan_id=plan_row.id,
            status="approved",
            approved_at=approved_at,
            is_mock=plan.is_mock,
            message="Campaign plan was already approved.",
            plan=plan,
        )

    approved_at = datetime.now(UTC)
    updated_payload = dict(plan_row.plan_payload or {})
    updated_payload["status"] = "approved"
    updated_payload["approved_at"] = approved_at.isoformat()

    plan_row.status = "approved"
    plan_row.approved_at = approved_at
    plan_row.plan_payload = updated_payload

    campaign.status = CampaignStatus.APPROVED.value
    campaign.approved_at = approved_at
    db.commit()

    plan = CampaignPlanSchema.model_validate(updated_payload)
    return ApproveResponse(
        campaign_id=campaign.id,
        plan_id=plan_row.id,
        status="approved",
        approved_at=approved_at,
        is_mock=plan.is_mock,
        message="Campaign plan approved successfully.",
        plan=plan,
    )
