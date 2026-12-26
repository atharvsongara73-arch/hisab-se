"""SQLAlchemy engine, session factory, and connectivity helpers."""

from collections.abc import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings
from app.core.logging import get_logger
from app.database.base import Base

logger = get_logger(__name__)


def build_engine(database_url: str) -> Engine:
    """Create a configured SQLAlchemy engine for PostgreSQL or SQLite."""
    kwargs: dict = {"future": True, "pool_pre_ping": True}
    if database_url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(database_url, **kwargs)

    if database_url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _enable_sqlite_fks(dbapi_conn, _connection_record) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


settings = get_settings()
engine = build_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped DB session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db_tables(target_engine: Engine | None = None) -> None:
    """Create tables directly (used only for dev/test when AUTO_CREATE_TABLES=true)."""
    import app.database.models  # noqa: F401 — ensure all models are registered on Base.metadata

    Base.metadata.create_all(bind=target_engine or engine)


def check_db_connection(db: Session) -> tuple[bool, str | None]:
    """Run a lightweight ping query and return (ok, error_message)."""
    try:
        db.execute(text("SELECT 1"))
        return True, None
    except Exception as exc:  # pragma: no cover - defensive health guard
        logger.warning("Database connectivity check failed: %s", exc)
        return False, str(exc)
