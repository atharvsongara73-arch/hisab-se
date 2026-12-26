"""SQLAlchemy 2.0 DeclarativeBase, shared portable column types, and mixins."""

import uuid
from datetime import UTC, datetime

from sqlalchemy import JSON, BigInteger, DateTime, Integer, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Native JSONB on PostgreSQL; standard JSON on SQLite for fast isolated tests.
JSONType = JSON().with_variant(JSONB(), "postgresql")

# BIGINT on PostgreSQL; INTEGER alias on SQLite so AUTOINCREMENT works reliably.
AutoBigInt = BigInteger().with_variant(Integer(), "sqlite")


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class Base(DeclarativeBase):
    """Shared declarative base for all HISAB SE ORM models."""


class UUIDPrimaryKeyMixin:
    """UUID primary key mixin for public-facing entities."""

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )


class TimestampMixin:
    """Timezone-aware created_at and updated_at columns."""

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )
