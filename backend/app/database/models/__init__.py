"""Export all SQLAlchemy ORM models so metadata discovery sees them."""

from app.database.models.audit_result import AuditResult
from app.database.models.campaign import Campaign, PlanningRun
from app.database.models.creator import Creator
from app.database.models.historical_post import HistoricalPost
from app.database.models.optimization import OptimizationAllocation, OptimizationResult
from app.database.models.plan_record import CampaignChatMessage, CampaignPlan
from app.database.models.prediction import Prediction
from app.database.models.trend_forecast import TrendForecast

__all__ = [
    "AuditResult",
    "Campaign",
    "CampaignChatMessage",
    "CampaignPlan",
    "Creator",
    "HistoricalPost",
    "OptimizationAllocation",
    "OptimizationResult",
    "PlanningRun",
    "Prediction",
    "TrendForecast",
]
