"""FastAPI dependency injection providers (synchronous, decoupled from ML modules)."""

from app.core.config import Settings, get_settings
from app.database.session import get_db  # noqa: F401


def get_settings_dep() -> Settings:
    """Provide runtime Settings singleton."""
    return get_settings()
