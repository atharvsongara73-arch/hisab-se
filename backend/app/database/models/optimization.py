"""OptimizationResult and OptimizationAllocation ORM models."""

import uuid
from datetime import datetime

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base, JSONType, UUIDPrimaryKeyMixin, utc_now


class OptimizationResult(UUIDPrimaryKeyMixin, Base):
    """Aggregate summary and constraint verification for one OR-Tools optimization run."""

    __tablename__ = "optimization_results"
    __table_args__ = (
        UniqueConstraint("run_id", name="uq_optimization_results_run"),
        CheckConstraint("total_spend_inr <= budget_inr", name="ck_opt_spend_within_budget"),
        CheckConstraint("selected_creator_count >= 4", name="ck_opt_min_creators"),
        CheckConstraint("mega_creator_count <= 2", name="ck_opt_max_mega"),
        Index("ix_opt_results_campaign_run", "campaign_id", "run_id"),
    )

    run_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("planning_runs.id", ondelete="CASCADE"), nullable=False
    )
    campaign_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("campaigns.id", ondelete="CASCADE"), nullable=False
    )
    solver_name: Mapped[str] = mapped_column(String(48), nullable=False, default="ortools_cp_sat")
    solver_status: Mapped[str] = mapped_column(String(32), nullable=False)
    budget_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    total_spend_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    remaining_budget_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    budget_utilization_pct: Mapped[float] = mapped_column(Float, nullable=False)
    selected_creator_count: Mapped[int] = mapped_column(Integer, nullable=False)
    mega_creator_count: Mapped[int] = mapped_column(Integer, nullable=False)
    total_posts: Mapped[int] = mapped_column(Integer, nullable=False)
    total_predicted_views: Mapped[float] = mapped_column(Float, nullable=False)
    total_predicted_views_low: Mapped[float] = mapped_column(Float, nullable=False)
    total_predicted_views_high: Mapped[float] = mapped_column(Float, nullable=False)
    total_predicted_engagement: Mapped[float] = mapped_column(Float, nullable=False)
    total_predicted_engagement_low: Mapped[float] = mapped_column(Float, nullable=False)
    total_predicted_engagement_high: Mapped[float] = mapped_column(Float, nullable=False)
    objective_value: Mapped[float] = mapped_column(Float, nullable=False)
    solve_time_ms: Mapped[int] = mapped_column(Integer, nullable=False)
    constraints_report: Mapped[list[dict]] = mapped_column(JSONType, nullable=False, default=list)
    excluded_summary: Mapped[dict] = mapped_column(JSONType, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )

    run = relationship("PlanningRun", back_populates="optimization_result")
    allocations = relationship(
        "OptimizationAllocation",
        back_populates="optimization_result",
        cascade="all, delete-orphan",
    )


class OptimizationAllocation(UUIDPrimaryKeyMixin, Base):
    """Individual creator budget allocation within an OptimizationResult."""

    __tablename__ = "optimization_allocations"
    __table_args__ = (
        UniqueConstraint(
            "optimization_result_id", "creator_id", name="uq_opt_alloc_result_creator"
        ),
        CheckConstraint("post_count >= 1 AND post_count <= 3", name="ck_opt_alloc_posts"),
        CheckConstraint(
            "total_cost_inr = post_count * unit_cost_inr",
            name="ck_opt_alloc_cost_math",
        ),
        CheckConstraint("total_cost_inr <= 350000", name="ck_opt_alloc_max_share_inr"),
    )

    optimization_result_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("optimization_results.id", ondelete="CASCADE"),
        nullable=False,
    )
    creator_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("creators.id", ondelete="CASCADE"), nullable=False
    )
    post_count: Mapped[int] = mapped_column(Integer, nullable=False)
    unit_cost_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    total_cost_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    budget_share_pct: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_views_total: Mapped[float] = mapped_column(Float, nullable=False)
    predicted_engagement_total: Mapped[float] = mapped_column(Float, nullable=False)
    utility_score: Mapped[float] = mapped_column(Float, nullable=False)
    rationale: Mapped[str] = mapped_column(Text, nullable=False, default="")

    optimization_result = relationship("OptimizationResult", back_populates="allocations")
    creator = relationship("Creator", back_populates="allocations")
