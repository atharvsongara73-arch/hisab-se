"""Initial HISAB SE database schema.

Revision ID: 0001_initial_schema
Revises: None
Create Date: 2026-12-24
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

json_type = sa.JSON().with_variant(postgresql.JSONB(astext_type=sa.Text()), "postgresql")
auto_bigint = sa.BigInteger().with_variant(sa.Integer(), "sqlite")


def upgrade() -> None:
    op.create_table(
        "creators",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("handle", sa.String(length=100), nullable=False, unique=True),
        sa.Column("display_name", sa.String(length=160), nullable=False),
        sa.Column("platform", sa.String(length=32), nullable=False),
        sa.Column("primary_category", sa.String(length=64), nullable=False),
        sa.Column("secondary_categories", json_type, nullable=False),
        sa.Column("language", sa.String(length=16), nullable=False),
        sa.Column("region", sa.String(length=32), nullable=False),
        sa.Column("follower_count", sa.BigInteger(), nullable=False),
        sa.Column("follower_tier", sa.String(length=16), nullable=False),
        sa.Column("cost_per_post_inr", sa.Integer(), nullable=False),
        sa.Column("account_age_months", sa.Float(), nullable=False),
        sa.Column("data_source", sa.String(length=32), nullable=False),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("follower_count >= 0", name="ck_creators_follower_nonneg"),
        sa.CheckConstraint(
            "cost_per_post_inr IN (5000, 12000, 40000, 120000, 300000)",
            name="ck_creators_valid_rate_card",
        ),
    )
    op.create_index("ix_creators_follower_tier", "creators", ["follower_tier"])
    op.create_index("ix_creators_primary_category", "creators", ["primary_category"])
    op.create_index("ix_creators_platform", "creators", ["platform"])

    op.create_table(
        "historical_posts",
        sa.Column("id", auto_bigint, primary_key=True, autoincrement=True),
        sa.Column(
            "creator_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("creators.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("external_post_id", sa.String(length=128), nullable=False, unique=True),
        sa.Column("published_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("topic", sa.String(length=64), nullable=False),
        sa.Column("content_type", sa.String(length=32), nullable=False),
        sa.Column("caption", sa.Text(), nullable=True),
        sa.Column("hashtags", json_type, nullable=False),
        sa.Column("views", sa.BigInteger(), nullable=False),
        sa.Column("likes", sa.Integer(), nullable=False),
        sa.Column("comments", sa.Integer(), nullable=False),
        sa.Column("shares", sa.Integer(), nullable=False),
        sa.Column("saves", sa.Integer(), nullable=True),
        sa.Column("engagement_rate", sa.Float(), nullable=False),
        sa.Column("follower_count_at_post", sa.BigInteger(), nullable=True),
        sa.Column("is_sponsored", sa.Boolean(), nullable=False),
        sa.Column("data_source", sa.String(length=32), nullable=False),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False),
        sa.Column("quality_flags", json_type, nullable=False),
        sa.CheckConstraint(
            "views >= 0 AND likes >= 0 AND comments >= 0 AND shares >= 0",
            name="ck_posts_metrics_nonneg",
        ),
    )
    op.create_index(
        "ix_posts_creator_published_desc", "historical_posts", ["creator_id", "published_at"]
    )
    op.create_index("ix_posts_topic_published", "historical_posts", ["topic", "published_at"])
    op.create_index("ix_posts_published_at", "historical_posts", ["published_at"])

    op.create_table(
        "campaigns",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(length=200), nullable=False),
        sa.Column("brief", sa.Text(), nullable=False),
        sa.Column("target_topics", json_type, nullable=False),
        sa.Column("target_categories", json_type, nullable=False),
        sa.Column("keywords", json_type, nullable=False),
        sa.Column("objective", sa.String(length=32), nullable=False),
        sa.Column("budget_inr", sa.Integer(), nullable=False),
        sa.Column("start_date", sa.Date(), nullable=False),
        sa.Column("duration_weeks", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("latest_run_id", sa.Uuid(as_uuid=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("budget_inr > 0", name="ck_campaigns_budget_positive"),
        sa.CheckConstraint(
            "duration_weeks >= 1 AND duration_weeks <= 52", name="ck_campaigns_duration_range"
        ),
    )
    op.create_index("ix_campaigns_status", "campaigns", ["status"])

    op.create_table(
        "planning_runs",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "campaign_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("campaigns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("status", sa.String(length=24), nullable=False),
        sa.Column("risk_mode", sa.String(length=24), nullable=False),
        sa.Column("strict_audit_filter", sa.Boolean(), nullable=False),
        sa.Column("model_version", sa.String(length=80), nullable=True),
        sa.Column("agent_statuses", json_type, nullable=False),
        sa.Column("warnings", json_type, nullable=False),
        sa.Column("conflict_resolutions", json_type, nullable=False),
        sa.Column("contains_synthetic_data", sa.Boolean(), nullable=False),
        sa.Column("total_duration_ms", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index(
        "ix_planning_runs_campaign_started", "planning_runs", ["campaign_id", "started_at"]
    )

    op.create_table(
        "trend_forecasts",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("planning_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "campaign_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("campaigns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("topic", sa.String(length=64), nullable=False),
        sa.Column("trend_score", sa.Float(), nullable=False),
        sa.Column("brief_alignment_score", sa.Float(), nullable=False),
        sa.Column("growth_rate_pct", sa.Float(), nullable=False),
        sa.Column("momentum_label", sa.String(length=24), nullable=False),
        sa.Column("weekly_forecast", json_type, nullable=False),
        sa.Column("historical_post_count", sa.Integer(), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=False),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False),
        sa.UniqueConstraint("run_id", "topic", name="uq_trend_forecasts_run_topic"),
    )
    op.create_index(
        "ix_trend_forecasts_campaign_run", "trend_forecasts", ["campaign_id", "run_id"]
    )

    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("planning_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "campaign_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("campaigns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "creator_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("creators.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("model_version", sa.String(length=80), nullable=False),
        sa.Column("prediction_source", sa.String(length=48), nullable=False),
        sa.Column("predicted_views", sa.Float(), nullable=False),
        sa.Column("predicted_views_low", sa.Float(), nullable=False),
        sa.Column("predicted_views_high", sa.Float(), nullable=False),
        sa.Column("predicted_engagement", sa.Float(), nullable=False),
        sa.Column("predicted_engagement_low", sa.Float(), nullable=False),
        sa.Column("predicted_engagement_high", sa.Float(), nullable=False),
        sa.Column("predicted_engagement_rate", sa.Float(), nullable=False),
        sa.Column("trend_multiplier", sa.Float(), nullable=False),
        sa.Column("adjusted_expected_score", sa.Float(), nullable=False),
        sa.Column("feature_snapshot", json_type, nullable=False),
        sa.Column("is_synthetic", sa.Boolean(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "creator_id", name="uq_predictions_run_creator"),
        sa.CheckConstraint(
            "predicted_views_low <= predicted_views AND predicted_views <= predicted_views_high",
            name="ck_predictions_views_bounds",
        ),
        sa.CheckConstraint(
            "predicted_engagement_low <= predicted_engagement "
            "AND predicted_engagement <= predicted_engagement_high",
            name="ck_predictions_engagement_bounds",
        ),
    )
    op.create_index("ix_predictions_campaign_run", "predictions", ["campaign_id", "run_id"])

    op.create_table(
        "audit_results",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("planning_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "campaign_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("campaigns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "creator_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("creators.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("anomaly_score", sa.Float(), nullable=False),
        sa.Column("risk_level", sa.String(length=24), nullable=False),
        sa.Column("anomaly_flags", json_type, nullable=False),
        sa.Column("relevance_score", sa.Float(), nullable=False),
        sa.Column("relevance_label", sa.String(length=24), nullable=False),
        sa.Column("matched_topics", json_type, nullable=False),
        sa.Column("eligible_for_optimization", sa.Boolean(), nullable=False),
        sa.Column("exclusion_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", "creator_id", name="uq_audit_results_run_creator"),
        sa.CheckConstraint(
            "anomaly_score >= 0.0 AND anomaly_score <= 1.0", name="ck_audit_anomaly_score_range"
        ),
        sa.CheckConstraint(
            "relevance_score >= 0.0 AND relevance_score <= 1.0",
            name="ck_audit_relevance_score_range",
        ),
    )
    op.create_index("ix_audit_results_campaign_run", "audit_results", ["campaign_id", "run_id"])

    op.create_table(
        "optimization_results",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "run_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("planning_runs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "campaign_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("campaigns.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("solver_name", sa.String(length=48), nullable=False),
        sa.Column("solver_status", sa.String(length=32), nullable=False),
        sa.Column("budget_inr", sa.Integer(), nullable=False),
        sa.Column("total_spend_inr", sa.Integer(), nullable=False),
        sa.Column("remaining_budget_inr", sa.Integer(), nullable=False),
        sa.Column("budget_utilization_pct", sa.Float(), nullable=False),
        sa.Column("selected_creator_count", sa.Integer(), nullable=False),
        sa.Column("mega_creator_count", sa.Integer(), nullable=False),
        sa.Column("total_posts", sa.Integer(), nullable=False),
        sa.Column("total_predicted_views", sa.Float(), nullable=False),
        sa.Column("total_predicted_views_low", sa.Float(), nullable=False),
        sa.Column("total_predicted_views_high", sa.Float(), nullable=False),
        sa.Column("total_predicted_engagement", sa.Float(), nullable=False),
        sa.Column("total_predicted_engagement_low", sa.Float(), nullable=False),
        sa.Column("total_predicted_engagement_high", sa.Float(), nullable=False),
        sa.Column("objective_value", sa.Float(), nullable=False),
        sa.Column("solve_time_ms", sa.Integer(), nullable=False),
        sa.Column("constraints_report", json_type, nullable=False),
        sa.Column("excluded_summary", json_type, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint("run_id", name="uq_optimization_results_run"),
        sa.CheckConstraint("total_spend_inr <= budget_inr", name="ck_opt_spend_within_budget"),
        sa.CheckConstraint("selected_creator_count >= 4", name="ck_opt_min_creators"),
        sa.CheckConstraint("mega_creator_count <= 2", name="ck_opt_max_mega"),
    )
    op.create_index(
        "ix_opt_results_campaign_run", "optimization_results", ["campaign_id", "run_id"]
    )

    op.create_table(
        "optimization_allocations",
        sa.Column("id", sa.Uuid(as_uuid=True), primary_key=True),
        sa.Column(
            "optimization_result_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("optimization_results.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "creator_id",
            sa.Uuid(as_uuid=True),
            sa.ForeignKey("creators.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("post_count", sa.Integer(), nullable=False),
        sa.Column("unit_cost_inr", sa.Integer(), nullable=False),
        sa.Column("total_cost_inr", sa.Integer(), nullable=False),
        sa.Column("budget_share_pct", sa.Float(), nullable=False),
        sa.Column("predicted_views_total", sa.Float(), nullable=False),
        sa.Column("predicted_engagement_total", sa.Float(), nullable=False),
        sa.Column("utility_score", sa.Float(), nullable=False),
        sa.Column("rationale", sa.Text(), nullable=False),
        sa.UniqueConstraint(
            "optimization_result_id", "creator_id", name="uq_opt_alloc_result_creator"
        ),
        sa.CheckConstraint("post_count >= 1 AND post_count <= 3", name="ck_opt_alloc_posts"),
        sa.CheckConstraint(
            "total_cost_inr = post_count * unit_cost_inr", name="ck_opt_alloc_cost_math"
        ),
        sa.CheckConstraint("total_cost_inr <= 350000", name="ck_opt_alloc_max_share_inr"),
    )


def downgrade() -> None:
    op.drop_table("optimization_allocations")
    op.drop_table("optimization_results")
    op.drop_table("audit_results")
    op.drop_table("predictions")
    op.drop_table("trend_forecasts")
    op.drop_table("planning_runs")
    op.drop_table("campaigns")
    op.drop_table("historical_posts")
    op.drop_table("creators")
