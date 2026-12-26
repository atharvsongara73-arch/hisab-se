"""Unit tests for deterministic follower tier and INR rate-card pricing."""

import pytest

from app.core.constants import FollowerTier
from app.core.pricing import get_cost_per_post_inr, get_follower_tier, is_mega_creator


@pytest.mark.unit
@pytest.mark.parametrize(
    ("followers", "expected_tier", "expected_cost", "expected_mega"),
    [
        (0, FollowerTier.NANO, 5_000, False),
        (9_999, FollowerTier.NANO, 5_000, False),
        (10_000, FollowerTier.MICRO, 12_000, False),
        (49_999, FollowerTier.MICRO, 12_000, False),
        (50_000, FollowerTier.MID, 40_000, False),
        (249_999, FollowerTier.MID, 40_000, False),
        (250_000, FollowerTier.MACRO, 120_000, False),
        (999_999, FollowerTier.MACRO, 120_000, False),
        (1_000_000, FollowerTier.MEGA, 300_000, True),
        (5_500_000, FollowerTier.MEGA, 300_000, True),
    ],
)
def test_rate_card_boundaries(followers, expected_tier, expected_cost, expected_mega):
    assert get_follower_tier(followers) == expected_tier
    assert get_cost_per_post_inr(followers) == expected_cost
    assert is_mega_creator(followers) is expected_mega


@pytest.mark.unit
def test_negative_followers_rejected():
    with pytest.raises(ValueError):
        get_follower_tier(-1)
    with pytest.raises(ValueError):
        get_cost_per_post_inr(-100)
