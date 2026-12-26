"""AuditResult ORM model storing Campaign Auditor Agent outputs."""

import uuid
from datetime import datetime

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, JSONType, UUIDPrimaryKeyMixin, utc_now


class AuditResult(UUIDPrimaryKeyMixin, Base):
    """Anomaly risk assessment and campaign-brief relevance per creator."""

    __tablename__ = "audit_results"
    __table_args__ = (
        UniqueConstraint("run_id", "creator_id", name="uq_audit_results_run_creator"),
        CheckConstraint(
            "anomaly_score >= 0.0 AND anomaly_score <= 1.0",
            name="ck_audit_anomaly_score_range",
        ),
        CheckConstraint(
            "relevance_score >= 0.0 AND relevance_score <= 1.0",
            name="ck_audit_relevance_score_range",
        ),
        Index("ix_audit_results_campaign_run", "campaign_id", "run_id"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("planning_runs.id", ondelete="CASCADE"), nullable=False
    )
    campaign_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False
    )
    creator_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("creators.id", ondelete="CASCADE"), nullable=False
    )
    anomaly_score: Mapped[float] = mapped_column(Float, nullable=False)
    risk_level: Mapped[str] = mapped_column(String(24), nullable=False)
    anomaly_flags: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False)
    relevance_label: Mapped[str] = mapped_column(String(24), nullable=False)
    matched_topics: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    eligible_for_optimization: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    exclusion_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    run = relationship("PlanningRun", back_populates="audit_results")
    creator = relationship("Creator", back_populates="audit_results")
