"""Health endpoint response schema."""

from pydantic import BaseModel

from app.schemas.plan import PlanningLimitsSchema


class DatabaseHealth(BaseModel):
    status: str
    dialect: str
    error: str | None = None


class DatasetHealth(BaseModel):
    creators_count: int
    historical_posts_count: int
    contains_synthetic_data: bool


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
    planner_mode: str
    is_mock_planner: bool
    database: DatabaseHealth
    dataset: DatasetHealth
    planning_limits: PlanningLimitsSchema
