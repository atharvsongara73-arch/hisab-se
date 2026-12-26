"""HistoricalPost ORM model."""

import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import DataSource
from app.database.base import AutoBigInt, Base, JSONType


class HistoricalPost(Base):
    """Historical social media post used for trends, ML training, and auditing."""

    __tablename__ = "historical_posts"
    __table_args__ = (
        CheckConstraint(
            "views >= 0 AND likes >= 0 AND comments >= 0 AND shares >= 0",
            name="ck_posts_metrics_nonneg",
        ),
        Index("ix_posts_creator_published_desc", "creator_id", "published_at"),
        Index("ix_posts_topic_published", "topic", "published_at"),
        Index("ix_posts_published_at", "published_at"),
    )

    id: Mapped[int] = mapped_column(AutoBigInt, primary_key=True, autoincrement=True)
    creator_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), ForeignKey("creators.id", ondelete="CASCADE"), nullable=False
    )
    external_post_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    topic: Mapped[str] = mapped_column(String(64), nullable=False)
    content_type: Mapped[str] = mapped_column(String(32), nullable=False, default="reel")
    caption: Mapped[str | None] = mapped_column(Text, nullable=True)
    hashtags: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    views: Mapped[int] = mapped_column(BigInteger, nullable=False)
    likes: Mapped[int] = mapped_column(Integer, nullable=False)
    comments: Mapped[int] = mapped_column(Integer, nullable=False)
    shares: Mapped[int] = mapped_column(Integer, nullable=False)
    saves: Mapped[int | None] = mapped_column(Integer, nullable=True)
    engagement_rate: Mapped[float] = mapped_column(Float, nullable=False)
    follower_count_at_post: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    is_sponsored: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    data_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default=DataSource.SYNTHETIC_DEMO.value
    )
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    quality_flags: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)

    creator = relationship("Creator", back_populates="posts")
