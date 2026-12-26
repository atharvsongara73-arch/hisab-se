"""Deterministic follower-tier and INR rate-card pricing helpers."""

from app.core.constants import DEFAULT_MEGA_CREATOR_THRESHOLD, RATE_CARD, FollowerTier


def get_follower_tier(follower_count: int) -> FollowerTier:
    """Map an exact follower count to its rate-card FollowerTier."""
    if follower_count < 0:
        raise ValueError(f"follower_count must be non-negative, got {follower_count}")
    for low, high, tier, _cost in RATE_CARD:
        if follower_count >= low and (high is None or follower_count <= high):
            return tier
    return FollowerTier.MEGA


def get_cost_per_post_inr(follower_count: int) -> int:
    """Return exact integer INR cost per post for a given follower count."""
    if follower_count < 0:
        raise ValueError(f"follower_count must be non-negative, got {follower_count}")
    for low, high, _tier, cost in RATE_CARD:
        if follower_count >= low and (high is None or follower_count <= high):
            return cost
    return RATE_CARD[-1][3]


def is_mega_creator(
    follower_count: int, threshold: int = DEFAULT_MEGA_CREATOR_THRESHOLD
) -> bool:
    """Return True if the creator qualifies as a 1M+ mega-creator."""
    return follower_count >= threshold


def get_rate_card_info(follower_count: int) -> tuple[FollowerTier, int, bool]:
    """Return (tier, cost_per_post_inr, is_mega) in one call."""
    tier = get_follower_tier(follower_count)
    cost = get_cost_per_post_inr(follower_count)
    return tier, cost, is_mega_creator(follower_count)
