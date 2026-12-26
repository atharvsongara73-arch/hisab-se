"""Prediction ORM model storing Influencer Intel Agent outputs."""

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
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, JSONType, UUIDPrimaryKeyMixin, utc_now


class Prediction(UUIDPrimaryKeyMixin, Base):
    """Per-creator predicted views and engagement with calibrated lower/upper ranges."""

    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("run_id", "creator_id", name="uq_predictions_run_creator"),
        CheckConstraint(
            "predicted_views_low <= predicted_views AND predicted_views <= predicted_views_high",
            name="ck_predictions_views_bounds",
        ),
        CheckConstraint(
            "predicted_engagement_low <= predicted_engagement "
            "AND predicted_engagement <= predicted_engagement_high",
            name="ck_predictions_engagement_bounds",
        ),
        Index("ix_predictions_campaign_run", "campaign_id", "run_id"),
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
    model_version: Mapped[str] = mapped_column(String(80), nullable=False)
    prediction_source: Mapped[str] = mapped_column(String(48), nullable=False, default="xgboost_ml")
    predicted_views: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_views_low: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_views_high: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_engagement: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_engagement_low: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_engagement_high: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_engagement_rate: Mapped[float] = mapped_column(Float, nullable=False)
    trend_multiplier: Mapped[float] = mapped_column(Float, nullable=False, default=1.0)
    adjusted_expected_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    feature_snapshot: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    run = relationship("PlanningRun", back_populates="predictions")
    creator = relationship("Creator", back_populates="predictions")
