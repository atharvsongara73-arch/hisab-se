"""Application settings loaded from environment variables."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.core.constants import (
    DEFAULT_FIXED_BUDGET_INR,
    DEFAULT_MAX_BUDGET_SHARE_PER_CREATOR,
    DEFAULT_MAX_MEGA_CREATORS,
    DEFAULT_MAX_POSTS_PER_CREATOR,
    DEFAULT_MEGA_CREATOR_THRESHOLD,
    DEFAULT_MIN_CREATORS,
)


class Settings(BaseSettings):
    """Typed runtime configuration sourced from env vars and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "HISAB SE API"
    app_version: str = "1.0.0"
    environment: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    # Database (SQLite by default; set DATABASE_URL to PostgreSQL connection string for Postgres)
    database_url: str = "sqlite:///./hisab_se.db"
    auto_create_tables: bool = True

    # CORS (comma-separated string in env)
    cors_origins: str = "http://localhost:5173"

    # Planner mode ("real" uses trained ML agents + OR-Tools CP-SAT + Gemini; set "mock_stub" to force stub)
    planner_mode: str = "real"

    # Paths
    data_dir: Path = Path("./data")
    model_dir: Path = Path("./trained_models")
    active_model_version: str = ""

    # Planning limits (all configurable via environment variables)
    fixed_budget_inr: int = Field(default=DEFAULT_FIXED_BUDGET_INR, gt=0)
    min_creators: int = Field(default=DEFAULT_MIN_CREATORS, ge=1)
    max_mega_creators: int = Field(default=DEFAULT_MAX_MEGA_CREATORS, ge=0)
    max_posts_per_creator: int = Field(default=DEFAULT_MAX_POSTS_PER_CREATOR, ge=1, le=10)
    max_budget_share_per_creator: float = Field(
        default=DEFAULT_MAX_BUDGET_SHARE_PER_CREATOR, gt=0.0, le=1.0
    )
    mega_creator_threshold: int = Field(default=DEFAULT_MEGA_CREATOR_THRESHOLD, ge=1)
    diminishing_return_weights: str = "1.0,0.90,0.80"
    solver_time_limit_seconds: float = Field(default=10.0, gt=0.0, le=120.0)

    # Agent thresholds
    trend_forecast_weeks: int = Field(default=4, ge=1, le=12)
    min_trend_history_weeks: int = Field(default=8, ge=2, le=52)
    trend_multiplier_min: float = Field(default=0.85, gt=0.0, le=1.0)
    trend_multiplier_max: float = Field(default=1.25, ge=1.0, le=3.0)
    anomaly_medium_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    anomaly_high_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    default_min_relevance_score: float = Field(default=0.15, ge=0.0, le=1.0)
    default_strict_audit_filter: bool = True
    anomaly_penalty_weight: float = Field(default=0.85, ge=0.0, le=1.0)

    @field_validator("anomaly_high_threshold")
    @classmethod
    def validate_thresholds(cls, high: float, info) -> float:
        medium = info.data.get("anomaly_medium_threshold", 0.45)
        if high < medium:
            raise ValueError("anomaly_high_threshold must be >= anomaly_medium_threshold")
        return high

    @property
    def cors_origins_list(self) -> list[str]:
        """Parse comma-separated CORS origins cleanly."""
        raw = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return raw if raw else ["http://localhost:5173"]

    @property
    def diminishing_weights_tuple(self) -> tuple[float, ...]:
        """Parse diminishing-return weights per post slot (1..max_posts_per_creator)."""
        values = [float(v.strip()) for v in self.diminishing_return_weights.split(",") if v.strip()]
        if not values:
            return tuple(1.0 for _ in range(self.max_posts_per_creator))
        if len(values) < self.max_posts_per_creator:
            values.extend([values[-1]] * (self.max_posts_per_creator - len(values)))
        return tuple(values[: self.max_posts_per_creator])

    @property
    def max_spend_per_creator_inr(self) -> int:
        """Exact integer maximum spend allowed per creator."""
        return int(self.fixed_budget_inr * self.max_budget_share_per_creator)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached singleton Settings instance."""
    return Settings()
