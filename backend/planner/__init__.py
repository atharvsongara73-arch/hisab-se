"""OR-Tools CP-SAT campaign planner wired to real Influencer Intel, Trend Scout, and Campaign Auditor."""

from planner.config import PlannerParams, PlanningLimits
from planner.disagreements import ALLOWED_RESOLUTION_CODES, detect_disagreements
from planner.engine import CampaignPlanner, PlannerContext, build_most_followed_baseline

__all__ = [
    "ALLOWED_RESOLUTION_CODES",
    "CampaignPlanner",
    "PlannerContext",
    "PlannerParams",
    "PlanningLimits",
    "build_most_followed_baseline",
    "detect_disagreements",
]
