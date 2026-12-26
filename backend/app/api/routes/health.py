"""Health check endpoint: GET /api/health."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_settings_dep
from app.core.config import Settings
from app.database.models import Creator, HistoricalPost
from app.database.session import check_db_connection
from app.schemas.health import DatabaseHealth, DatasetHealth, HealthResponse
from app.services.campaign_service import build_planning_limits

router = APIRouter(tags=["Health"])


@router.get("/api/health", response_model=HealthResponse, summary="Check service health")
def get_health(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings_dep),
) -> HealthResponse:
    """Report API, database dialect/connectivity, dataset counts, planner mode, and limits."""
    db_ok, db_err = check_db_connection(db)
    dialect = db.bind.dialect.name if db.bind is not None else "unknown"
    creators_count = 0
    posts_count = 0
    contains_synthetic = False

    if db_ok:
        try:
            creators_count = int(db.scalar(select(func.count(Creator.id))) or 0)
            posts_count = int(db.scalar(select(func.count(HistoricalPost.id))) or 0)
            syn_creator = db.scalar(
                select(Creator.id).where(Creator.is_synthetic.is_(True)).limit(1)
            )
            contains_synthetic = syn_creator is not None
        except Exception as exc:
            db_ok = False
            db_err = str(exc)

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.app_name,
        version=settings.app_version,
        planner_mode=settings.planner_mode,
        is_mock_planner=(settings.planner_mode == "mock_stub"),
        database=DatabaseHealth(
            status="connected" if db_ok else "error",
            dialect=dialect,
            error=db_err,
        ),
        dataset=DatasetHealth(
            creators_count=creators_count,
            historical_posts_count=posts_count,
            contains_synthetic_data=contains_synthetic,
        ),
        planning_limits=build_planning_limits(settings),
    )
