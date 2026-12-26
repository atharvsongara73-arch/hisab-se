"""Creator ORM model."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Float,
    Index,
    Integer,
    String,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.constants import DataSource
from app.database.base import Base, JSONType, TimestampMixin, UUIDPrimaryKeyMixin


class Creator(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """Social media creator profile with deterministic rate-card cost."""

    __tablename__ = "creators"
    __table_args__ = (
        CheckConstraint("follower_count >= 0", name="ck_creators_follower_nonneg"),
        CheckConstraint(
            "cost_per_post_inr IN (5000, 12000, 40000, 120000, 300000)",
            name="ck_creators_valid_rate_card",
        ),
        Index("ix_creators_follower_tier", "follower_tier"),
        Index("ix_creators_primary_category", "primary_category"),
        Index("ix_creators_platform", "platform"),
    )

    handle: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(160), nullable=False)
    platform: Mapped[str] = mapped_column(String(32), nullable=False, default="instagram")
    primary_category: Mapped[str] = mapped_column(String(64), nullable=False)
    secondary_categories: Mapped[list[str]] = mapped_column(JSONType, nullable=False, default=list)
    language: Mapped[str] = mapped_column(String(16), nullable=False, default="en")
    region: Mapped[str] = mapped_column(String(32), nullable=False, default="IN")
    follower_count: Mapped[int] = mapped_column(BigInteger, nullable=False)
    follower_tier: Mapped[str] = mapped_column(String(16), nullable=False)
    cost_per_post_inr: Mapped[int] = mapped_column(Integer, nullable=False)
    account_age_months: Mapped[float] = mapped_column(Float, nullable=False, default=24.0)
    data_source: Mapped[str] = mapped_column(
        String(32), nullable=False, default=DataSource.SYNTHETIC_DEMO.value
    )
    is_synthetic: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)

    posts = relationship("HistoricalPost", back_populates="creator", cascade="all, delete-orphan")
    predictions = relationship("Prediction", back_populates="creator")
    audit_results = relationship("AuditResult", back_populates="creator")
    allocations = relationship("OptimizationAllocation", back_populates="creator")
