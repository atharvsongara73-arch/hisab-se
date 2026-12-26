"""Campaign and PlanningRun ORM models."""

import uuid
from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import (
    DEFAULT_FIXED_BUDGET_INR,
    CampaignObjective,
    CampaignStatus,
    RunStatus,
)
from app.database.base import Base, JSONType, TimestampMixin, UUIDPrimaryKeyMixin, utc_now


class Campaign(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Marketing campaign brief and optimization configuration."""

    __tablename__ = "campaigns"
    __table_args__ = (
        CheckConstraint("budget_inr > 0", name="ck_campaigns_budget_positive"),
        CheckConstraint(
            "duration_weeks >= 1 AND duration_weeks <= 52",
            name="ck_campaigns_duration_range",
        ),
        Index("ix_campaigns_status", "status"),
    )

    name: Mapped[str] = mapped_column(String(200), nullable=False)
    brief: Mapped[str] = mapped_column(Text, nullable=False)
    target_topics: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    target_categories: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    keywords: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    objective: Mapped[str] = mapped_column(
        String(32), nullable=False, default=CampaignObjective.BALANCED.value
    )
    budget_inr: Mapped[int] = mapped_column(Integer, nullable=False, default=DEFAULT_FIXED_BUDGET_INR)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    duration_weeks: Mapped[int] = mapped_column(Integer, nullable=False, default=4)
    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default=CampaignStatus.DRAFT.value
    )
    latest_run_id: Mapped[uuid.UUID | None] = mapped_column(Uuid(as_uuid=True), nullable=True)
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    runs = relationship("PlanningRun", back_populates="campaign", cascade="all, delete-orphan")
    plans = relationship("CampaignPlan", back_populates="campaign", cascade="all, delete-orphan")
    chat_messages = relationship(
        "CampaignChatMessage", back_populates="campaign", cascade="all, delete-orphan"
    )


class PlanningRun(UUIDPrimaryKeyMixin, Base):
    """Tracks a single orchestrated execution across all three agents and the optimizer."""

    __tablename__ = "planning_runs"
    __table_args__ = (
        Index("ix_planning_runs_campaign_started", "campaign_id", "started_at"),
    )

    campaign_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(24), nullable=False, default=RunStatus.RUNNING.value)
    risk_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="expected")
    strict_audit_filter: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    model_version: Mapped[str | None] = mapped_column(String(80), nullable=True)
    agent_statuses: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    warnings: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    conflict_resolutions: Mapped[list[dict]] = mapped_column(JSONType, nullable=False, default=list)
    contains_synthetic_data: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    total_duration_ms: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    campaign = relationship("Campaign", back_populates="runs")
    trend_forecasts = relationship(
        "TrendForecast", back_populates="run", cascade="all, delete-orphan"
    )
    predictions = relationship("Prediction", back_populates="run", cascade="all, delete-orphan")
    audit_results = relationship("AuditResult", back_populates="run", cascade="all, delete-orphan")
    optimization_result = relationship(
        "OptimizationResult",
        back_populates="run",
        uselist=False,
        cascade="all, delete-orphan",
    )
