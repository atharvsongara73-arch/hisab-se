"""FastAPI application factory, middleware, error handlers, and lifespan setup."""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.routes import campaigns, creators, health
from app.core.config import get_settings
from app.core.exceptions import AppError, format_error_payload
from app.core.logging import configure_logging, get_logger, request_id_ctx
from sqlalchemy import func, select

from app.database.models import Creator
from app.database.session import SessionLocal, init_db_tables

logger = get_logger(__name__)


def _auto_seed_sqlite_if_empty(settings) -> None:
    """Populate SQLite creators table automatically on first start when empty."""
    if not settings.database_url.startswith("sqlite") or settings.planner_mode == "mock_stub":
        return
    try:
        db = SessionLocal()
        try:
            count = int(db.scalar(select(func.count(Creator.id))) or 0)
        finally:
            db.close()
        if count > 0:
            return
        from scripts.seed_youtube_creators import seed_youtube_creators

        c_added, p_added = seed_youtube_creators(clear_synthetic=False)
        logger.info("Auto-seeded SQLite database on first start: %d creator(s), %d post(s).", c_added, p_added)
    except Exception as exc:
        logger.warning("SQLite auto-seed skipped (%s): %s", type(exc).__name__, exc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(settings.log_level)

    if settings.auto_create_tables or settings.database_url.startswith("sqlite"):
        logger.info("Ensuring database schema exists (AUTO_CREATE_TABLES / SQLite default).")
        init_db_tables()
        _auto_seed_sqlite_if_empty(settings)

    logger.info(
        "%s v%s started (env=%s, planner_mode=%s, cors=%s).",
        settings.app_name,
        settings.app_version,
        settings.environment,
        settings.planner_mode,
        settings.cors_origins_list,
    )
    yield
    logger.info("%s shutting down.", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the synchronous FastAPI application instance."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "HISAB SE backend API for the ENCODE 2027 challenge. "
            "Synchronous FastAPI + SQLAlchemy (SQLite default, PostgreSQL optional via DATABASE_URL). "
            "Powered by real trained YouTube agents (Influencer Intel, Trend Scout, Campaign Auditor), "
            "OR-Tools CP-SAT optimization, and narrowly scoped Gemini narration with deterministic fallback."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    # Configurable CORS (default: http://localhost:5173)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID"],
    )

    @app.middleware("http")
    async def request_id_and_logging_middleware(request: Request, call_next):
        req_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:12]}"
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = int(round((time.perf_counter() - start) * 1000.0))
            response.headers["X-Request-ID"] = req_id
            logger.info(
                "HTTP %s %s -> %s (%sms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
            )
            return response
        finally:
            request_id_ctx.reset(token)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=format_error_payload(
                code=exc.code,
                message=exc.message,
                details=exc.details,
                request_id=request_id_ctx.get(),
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=format_error_payload(
                code="VALIDATION_ERROR",
                message="Request validation failed.",
                details=exc.errors(),
                request_id=request_id_ctx.get(),
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = "NOT_FOUND" if exc.status_code == 404 else f"HTTP_{exc.status_code}"
        return JSONResponse(
            status_code=exc.status_code,
            content=format_error_payload(
                code=code,
                message=str(exc.detail),
                request_id=request_id_ctx.get(),
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content=format_error_payload(
                code="INTERNAL_SERVER_ERROR",
                message="An unexpected internal server error occurred.",
                request_id=request_id_ctx.get(),
            ),
        )

    app.include_router(health.router)
    app.include_router(creators.router)
    app.include_router(campaigns.router)
    return app


app = create_app()
