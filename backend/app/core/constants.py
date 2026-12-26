"""Domain constants, enums, and challenge rules for HISAB SE."""

from enum import StrEnum


class FollowerTier(StrEnum):
    """Creator follower tier buckets aligned with the challenge rate card."""

    NANO = "nano"
    MICRO = "micro"
    MID = "mid"
    MACRO = "macro"
    MEGA = "mega"


class CampaignObjective(StrEnum):
    """Supported optimization objectives for a campaign."""

    MAXIMIZE_VIEWS = "maximize_views"
    MAXIMIZE_ENGAGEMENT = "maximize_engagement"
    BALANCED = "balanced"


class CampaignStatus(StrEnum):
    """Lifecycle status of a campaign."""

    DRAFT = "draft"
    APPROVED = "approved"
    PLANNING = "planning"
    PLANNED = "planned"
    DEGRADED = "degraded"
    FAILED = "failed"


class RunStatus(StrEnum):
    """Execution status of a single planning run."""

    RUNNING = "running"
    COMPLETED = "completed"
    DEGRADED = "degraded"
    FAILED = "failed"


class AgentStatus(StrEnum):
    """Execution status of an individual agent within a planning run."""

    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    SKIPPED = "skipped"


class RiskMode(StrEnum):
    """How prediction uncertainty intervals influence optimizer utility."""

    CONSERVATIVE = "conservative"
    EXPECTED = "expected"
    AGGRESSIVE = "aggressive"


class RiskLevel(StrEnum):
    """Auditor risk classification based on anomaly score."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class RelevanceLabel(StrEnum):
    """Brief relevance classification produced by the Campaign Auditor."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    IRRELEVANT = "irrelevant"


class MomentumLabel(StrEnum):
    """Topic momentum classification produced by Trend Scout."""

    EMERGING = "emerging"
    RISING = "rising"
    STABLE = "stable"
    DECLINING = "declining"


class DataSource(StrEnum):
    """Explicit data provenance tag."""

    SYNTHETIC_DEMO = "synthetic_demo"
    IMPORTED_DATASET = "imported_dataset"


# Canonical rate card: (min_followers_inclusive, max_followers_inclusive_or_None, tier, cost_per_post_inr)
RATE_CARD: tuple[tuple[int, int | None, FollowerTier, int], ...] = (
    (0, 9_999, FollowerTier.NANO, 5_000),
    (10_000, 49_999, FollowerTier.MICRO, 12_000),
    (50_000, 249_999, FollowerTier.MID, 40_000),
    (250_000, 999_999, FollowerTier.MACRO, 120_000),
    (1_000_000, None, FollowerTier.MEGA, 300_000),
)

VALID_COST_PER_POST_VALUES: frozenset[int] = frozenset(entry[3] for entry in RATE_CARD)

DEFAULT_FIXED_BUDGET_INR = 1_000_000
DEFAULT_MIN_CREATORS = 4
DEFAULT_MAX_MEGA_CREATORS = 2
DEFAULT_MAX_POSTS_PER_CREATOR = 3
DEFAULT_MAX_BUDGET_SHARE_PER_CREATOR = 0.35
DEFAULT_MEGA_CREATOR_THRESHOLD = 1_000_000

SYNTHETIC_DATA_DISCLAIMER = (
    "Demo results use clearly labeled synthetic historical creator data generated for "
    "ENCODE 2027 evaluation. Do not treat synthetic demo figures as real-world endorsements "
    "or live platform guarantees."
)
