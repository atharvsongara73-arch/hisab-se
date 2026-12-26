"""ORM models for persisted campaign plans (mock or real) and chat history."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, JSONType, UUIDPrimaryKeyMixin, utc_now


class CampaignPlan(UUIDPrimaryKeyMixin, Base):
    """Stores a versioned campaign plan payload (draft or approved)."""

    __tablename__ = "campaign_plans"
    __table_args__ = (
        Index("ix_campaign_plans_campaign_version", "campaign_id", "version"),
    )

    campaign_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="draft")
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    trigger: Mapped[str] = mapped_column(String(24), nullable=False, default="plan")
    plan_payload: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    llm_cost_usd: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    latency_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    campaign = relationship("Campaign", back_populates="plans")


class CampaignChatMessage(UUIDPrimaryKeyMixin, Base):
    """Stores manager chat turns and assistant replies linked to a campaign."""

    __tablename__ = "campaign_chat_messages"
    __table_args__ = (
        Index("ix_campaign_chat_campaign_created", "campaign_id", "created_at"),
    )

    campaign_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False
    )
    plan_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaign_plans.id", ondelete="SET NULL"), nullable=True
    )
    role: Mapped[str] = mapped_column(String(16), nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    is_mock: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    campaign = relationship("Campaign", back_populates="chat_messages")
