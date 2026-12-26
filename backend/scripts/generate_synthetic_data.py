"""Reproducible synthetic dataset generator for HISAB SE (ENCODE 2027 demo).

IMPORTANT: All generated records are explicitly labeled synthetic demo data
(`data_source="synthetic_demo"`, `is_synthetic=True`). Do not present them as
real creator metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.constants import DataSource, FollowerTier
from app.core.pricing import get_cost_per_post_inr, get_follower_tier

FIRST_NAMES = [
    "Aarav", "Ananya", "Arjun", "Diya", "Ishaan", "Kavya", "Meera", "Nikhil",
    "Priya", "Rohan", "Sanya", "Siddharth", "Tanvi", "Vikram", "Zoya", "Aditya",
    "Bhavna", "Dev", "Esha", "Farhan", "Gaurav", "Harini", "Karan", "Lavanya",
    "Manav", "Neha", "Omkar", "Pooja", "Rahul", "Shruti", "Tarun", "Varun",
]

LAST_NAMES = [
    "Nair", "Sharma", "Verma", "Patel", "Iyer", "Rao", "Gupta", "Mehta",
    "Kapoor", "Desai", "Menon", "Reddy", "Bose", "Kulkarni", "Joshi", "Malhotra",
    "Bhat", "Chauhan", "Das", "Hegde", "Jain", "Khanna", "Pillai", "Sen",
]

PLATFORMS = ["instagram", "youtube", "x"]
PLATFORM_PROBS = [0.62, 0.28, 0.10]

LANGUAGES = ["en", "hi", "ta", "mr", "bn"]
LANG_PROBS = [0.58, 0.26, 0.06, 0.05, 0.05]

CONTENT_TYPES = ["reel", "short", "video", "carousel", "static"]
CONTENT_TYPE_MULTIPLIERS = {
    "reel": 1.32,
    "short": 1.25,
    "video": 1.08,
    "carousel": 0.90,
    "static": 0.72,
}

# Category -> list of (topic, trend_slope_per_year, seasonal_amp, keywords)
CATEGORY_TOPICS: dict[str, list[tuple[str, float, float, list[str]]]] = {
    "technology": [
        ("ai_gadgets", 0.95, 0.12, ["ai", "smart", "gadgets", "tech", "earbuds", "wearable"]),
        ("wireless_audio", 0.72, 0.10, ["earbuds", "audio", "anc", "sound", "bluetooth"]),
        ("smartphones_review", 0.12, 0.18, ["phone", "camera", "battery", "review", "android"]),
        ("legacy_accessories", -0.45, 0.05, ["cables", "covers", "chargers", "adapters"]),
    ],
    "fitness": [
        ("fitness_tech", 0.85, 0.14, ["workout", "tracker", "smartwatch", "recovery", "ai"]),
        ("strength_training", 0.25, 0.10, ["gym", "protein", "lift", "workout", "routine"]),
        ("home_workouts", -0.18, 0.22, ["yoga", "home", "mobility", "cardio", "mat"]),
    ],
    "beauty": [
        ("clean_skincare", 0.62, 0.12, ["serum", "spf", "glow", "skincare", "minimal"]),
        ("monsoon_skincare", 0.05, 0.35, ["humidity", "skin", "hydration", "cleanser"]),
        ("heavy_makeup_hauls", -0.35, 0.08, ["lipstick", "palette", "haul", "glam"]),
    ],
    "finance": [
        ("upi_fintech", 0.78, 0.08, ["upi", "payments", "credit", "fintech", "cashback"]),
        ("index_investing", 0.42, 0.12, ["sip", "nifty", "mutualfunds", "wealth", "tax"]),
        ("crypto_trading", -0.38, 0.25, ["tokens", "altcoin", "trading", "blockchain"]),
    ],
    "food": [
        ("high_protein_recipes", 0.68, 0.10, ["protein", "mealprep", "healthy", "recipe"]),
        ("street_food_india", 0.14, 0.16, ["chaat", "biryani", "streetfood", "mumbai", "delhi"]),
        ("quick_desserts", -0.12, 0.18, ["baking", "cake", "sweet", "chocolate"]),
    ],
    "travel": [
        ("workation_india", 0.55, 0.20, ["workation", "goa", "himachal", "wifi", "travel"]),
        ("weekend_getaways", 0.18, 0.24, ["roadtrip", "trek", "budget", "stay"]),
        ("luxury_resorts", -0.22, 0.15, ["villa", "resort", "spa", "suite"]),
    ],
    "gaming": [
        ("mobile_esports", 0.64, 0.15, ["bgmi", "esports", "fps", "mobile", "tournament"]),
        ("indie_pc_games", 0.30, 0.10, ["steam", "pc", "indie", "stream", "review"]),
        ("retro_console_mods", -0.28, 0.06, ["emulator", "retro", "arcade", "crt"]),
    ],
    "fashion": [
        ("sustainable_fashion", 0.70, 0.12, ["thrift", "cotton", "handloom", "sustainable"]),
        ("ethnic_streetwear", 0.44, 0.25, ["kurta", "streetwear", "festive", "styling"]),
        ("fast_fashion_hauls", -0.40, 0.10, ["haul", "sale", "trendy", "outfit"]),
    ],
    "education": [
        ("ai_upskilling", 0.90, 0.10, ["python", "ai", "coding", "career", "upskill"]),
        ("exam_prep", 0.08, 0.30, ["gate", "cat", "upsc", "study", "notes"]),
        ("general_trivia", -0.20, 0.06, ["facts", "quiz", "history", "shorts"]),
    ],
    "lifestyle": [
        ("commuter_productivity", 0.66, 0.12, ["commute", "audio", "podcast", "desk", "routine"]),
        ("minimal_living", 0.32, 0.10, ["minimal", "declutter", "habits", "home"]),
        ("daily_vlogs", -0.15, 0.14, ["vlog", "weekend", "dayinmylife", "coffee"]),
    ],
}

CATEGORIES = list(CATEGORY_TOPICS.keys())

TIER_SPECS = [
    (FollowerTier.NANO, 80, 1_500, 9_950, 0.068),
    (FollowerTier.MICRO, 100, 10_200, 49_800, 0.052),
    (FollowerTier.MID, 90, 50_500, 248_000, 0.039),
    (FollowerTier.MACRO, 60, 252_000, 995_000, 0.028),
    (FollowerTier.MEGA, 30, 1_020_000, 4_800_000, 0.019),
]

CAPTION_TEMPLATES = [
    "Deep dive into {topic_label}: what actually works for {kw1} and {kw2} in real daily use.",
    "Testing {kw1} tips this week! My honest take on {topic_label} and {kw2} upgrades.",
    "Top 3 lessons from switching to {kw1} for {topic_label}. Save this for {kw2}!",
    "Weekend breakdown: {topic_label} comparison covering {kw1}, {kw2}, and value for money.",
    "Why everyone is talking about {topic_label} right now — quick thoughts on {kw1} & {kw2}.",
    "Practical {topic_label} guide for beginners exploring {kw1} without overpaying for {kw2}.",
]


def _sample_log_uniform(rng: np.random.Generator, low: int, high: int) -> int:
    return int(round(math.exp(rng.uniform(math.log(low), math.log(high)))))


def generate_dataset(
    *,
    seed: int = 2027,
    end_date: datetime | None = None,
    min_posts_per_creator: int = 45,
    max_posts_per_creator: int = 55,
    anomaly_fraction: float = 0.06,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate creators, historical posts (12 months), and eval-only anomaly ground truth."""
    rng = np.random.default_rng(seed)
    ref_end = end_date or datetime(2026, 12, 20, 23, 59, 59, tzinfo=UTC)
    start_window = ref_end - timedelta(days=364)

    creator_rows: list[dict] = []
    anomaly_eval_rows: list[dict] = []
    post_rows: list[dict] = []

    used_handles: set[str] = set()
    creator_index = 0

    for _tier_enum, count, f_low, f_high, base_er in TIER_SPECS:
        for _ in range(count):
            creator_index += 1
            first = str(rng.choice(FIRST_NAMES))
            last = str(rng.choice(LAST_NAMES))
            primary_cat = str(rng.choice(CATEGORIES))
            secondary_pool = [c for c in CATEGORIES if c != primary_cat]
            num_secondary = int(rng.choice([1, 2], p=[0.65, 0.35]))
            secondary_cats = [str(c) for c in rng.choice(secondary_pool, size=num_secondary, replace=False)]

            handle_base = f"@{first.lower()}_{last.lower()}_{primary_cat[:4]}_{creator_index:03d}"
            while handle_base in used_handles:
                handle_base += "x"
            used_handles.add(handle_base)

            followers = _sample_log_uniform(rng, f_low, f_high)
            tier = get_follower_tier(followers)
            cost_inr = get_cost_per_post_inr(followers)
            platform = str(rng.choice(PLATFORMS, p=PLATFORM_PROBS))
            language = str(rng.choice(LANGUAGES, p=LANG_PROBS))
            account_age_months = round(float(rng.uniform(8.0, 96.0)), 1)

            creator_id_key = f"creator_{creator_index:04d}"
            latent_quality = float(np.clip(rng.lognormal(mean=0.0, sigma=0.32), 0.45, 2.2))

            # Assign anomaly profile for a small fraction (kept strictly out of DB & features)
            is_anomalous = rng.random() < anomaly_fraction
            anomaly_pattern = "none"
            if is_anomalous:
                anomaly_pattern = str(
                    rng.choice(
                        [
                            "inflated_likes_low_comments",
                            "extreme_er_pod",
                            "uniform_bot_views",
                            "burst_spam_spikes",
                        ]
                    )
                )

            creator_rows.append(
                {
                    "creator_key": creator_id_key,
                    "handle": handle_base,
                    "display_name": f"{first} {last}",
                    "platform": platform,
                    "primary_category": primary_cat,
                    "secondary_categories": json.dumps(secondary_cats),
                    "language": language,
                    "region": "IN",
                    "follower_count": followers,
                    "follower_tier": tier.value,
                    "cost_per_post_inr": cost_inr,
                    "account_age_months": account_age_months,
                    "data_source": DataSource.SYNTHETIC_DEMO.value,
                    "is_synthetic": True,
                }
            )
            anomaly_eval_rows.append(
                {
                    "creator_key": creator_id_key,
                    "handle": handle_base,
                    "is_injected_anomaly": is_anomalous,
                    "anomaly_pattern": anomaly_pattern,
                }
            )

            # Generate 45–55 posts spanning the full 12-month window
            n_posts = int(rng.integers(min_posts_per_creator, max_posts_per_creator + 1))
            if anomaly_pattern == "burst_spam_spikes":
                # 65% spread out, 35% compressed into a 3-day burst near end
                n_normal = int(n_posts * 0.65)
                n_burst = n_posts - n_normal
                normal_days = rng.uniform(0, 355, size=n_normal)
                burst_start = float(rng.uniform(310, 358))
                burst_days = rng.uniform(burst_start, burst_start + 2.5, size=n_burst)
                day_offsets = np.sort(np.concatenate([normal_days, burst_days]))
            else:
                day_offsets = np.sort(rng.uniform(0, 364.5, size=n_posts))

            primary_topics = CATEGORY_TOPICS[primary_cat]
            secondary_topics = [t for sc in secondary_cats for t in CATEGORY_TOPICS[sc]]
            uniform_view_anchor = int(followers * rng.uniform(0.32, 0.48))

            for p_idx, day_off in enumerate(day_offsets):
                published_at = start_window + timedelta(days=float(day_off))
                progress = float(day_off) / 364.0  # 0..1 across the 12 months
                week_idx = progress * 52.0

                # Pick primary category topic 75% of time, secondary 25%
                if rng.random() < 0.75 or not secondary_topics:
                    topic, slope, seasonal_amp, kws = primary_topics[
                        int(rng.integers(0, len(primary_topics)))
                    ]
                else:
                    topic, slope, seasonal_amp, kws = secondary_topics[
                        int(rng.integers(0, len(secondary_topics)))
                    ]

                # Topic trend multiplier evolves across the 12 months
                seasonal = 1.0 + seasonal_amp * math.sin(2.0 * math.pi * (week_idx - 8.0) / 52.0)
                trend_factor = max(0.35, (1.0 + slope * progress) * seasonal)

                # Platform & content type adjustment
                if platform == "youtube":
                    ctype = str(rng.choice(["short", "video"], p=[0.45, 0.55]))
                elif platform == "x":
                    ctype = str(rng.choice(["static", "carousel", "video"], p=[0.6, 0.25, 0.15]))
                else:
                    ctype = str(
                        rng.choice(
                            ["reel", "carousel", "static"],
                            p=[0.55, 0.28, 0.17],
                        )
                    )
                ctype_mult = CONTENT_TYPE_MULTIPLIERS[ctype]

                # Follower growth trajectory leading to current follower_count
                growth_frac = 0.78 + 0.22 * progress
                hist_followers = max(250, int(round(followers * growth_frac)))

                # Natural day-of-week effect (Fri-Sun slightly higher)
                dow_mult = 1.12 if published_at.weekday() >= 4 else 0.96

                # Base views: sub-linear scaling with followers + quality + trend + lognormal noise
                base_reach_ratio = float(np.clip(0.38 * (100_000 / max(hist_followers, 5_000)) ** 0.18, 0.12, 0.95))
                noise = float(rng.lognormal(mean=0.0, sigma=0.35))
                views = int(
                    max(
                        120,
                        round(hist_followers * base_reach_ratio * latent_quality * trend_factor * ctype_mult * dow_mult * noise),
                    )
                )

                is_sponsored = bool(rng.random() < 0.14)
                sponsored_mult = 0.88 if is_sponsored else 1.0
                er = float(np.clip(base_er * latent_quality * sponsored_mult * rng.lognormal(0.0, 0.22), 0.004, 0.20))

                # Apply anomaly injections cleanly
                if anomaly_pattern == "uniform_bot_views":
                    views = int(max(500, uniform_view_anchor + rng.integers(-40, 41)))
                    likes = int(max(5, round(views * rng.uniform(0.015, 0.018))))
                    comments = int(max(0, round(likes * rng.uniform(0.001, 0.004))))
                    shares = int(max(0, round(likes * rng.uniform(0.005, 0.015))))
                elif anomaly_pattern == "inflated_likes_low_comments":
                    views = int(round(views * rng.uniform(1.6, 2.5)))
                    likes = int(max(10, round(views * rng.uniform(0.14, 0.24))))
                    comments = int(max(0, rng.integers(0, 3)))
                    shares = int(max(0, round(likes * rng.uniform(0.002, 0.008))))
                elif anomaly_pattern == "extreme_er_pod":
                    er = float(np.clip(base_er * rng.uniform(4.8, 7.2), 0.16, 0.42))
                    likes = int(round(views * er * 0.82))
                    comments = int(round(views * er * 0.14))
                    shares = int(round(views * er * 0.04))
                elif anomaly_pattern == "burst_spam_spikes" and p_idx >= int(n_posts * 0.65):
                    views = int(round(views * rng.uniform(2.5, 4.5)))
                    likes = int(round(views * rng.uniform(0.12, 0.22)))
                    comments = int(max(0, rng.integers(0, 4)))
                    shares = int(max(0, round(likes * 0.01)))
                else:
                    total_eng = max(5, int(round(views * er)))
                    likes = int(round(total_eng * rng.uniform(0.76, 0.86)))
                    comments = int(round(total_eng * rng.uniform(0.05, 0.11)))
                    shares = max(0, total_eng - likes - comments)

                computed_er = round((likes + comments + shares) / max(views, 1), 6)

                quality_flags: list[str] = []
                # Realistic missingness on optional fields (~3% saves, ~2% caption, ~1% follower snapshot)
                saves_val: int | None
                if rng.random() < 0.03:
                    saves_val = None
                    quality_flags.append("missing_saves")
                else:
                    saves_val = int(max(0, round(likes * rng.uniform(0.04, 0.22))))

                topic_label = topic.replace("_", " ")
                kw1, kw2 = rng.choice(kws, size=2, replace=False)
                template = str(rng.choice(CAPTION_TEMPLATES))
                caption_val: str | None
                if rng.random() < 0.02:
                    caption_val = None
                    quality_flags.append("missing_caption")
                else:
                    caption_val = template.format(topic_label=topic_label, kw1=kw1, kw2=kw2)

                hashtags = list({f"#{topic.replace('_', '')}", f"#{kw1}", f"#{kw2}", f"#{primary_cat}"})

                f_at_post: int | None
                if rng.random() < 0.01:
                    f_at_post = None
                    quality_flags.append("missing_follower_snapshot")
                else:
                    f_at_post = hist_followers

                post_rows.append(
                    {
                        "creator_key": creator_id_key,
                        "external_post_id": f"syn_{creator_index:04d}_{p_idx + 1:03d}",
                        "published_at": published_at.isoformat(),
                        "topic": topic,
                        "content_type": ctype,
                        "caption": caption_val,
                        "hashtags": json.dumps(hashtags),
                        "views": views,
                        "likes": likes,
                        "comments": comments,
                        "shares": shares,
                        "saves": saves_val,
                        "engagement_rate": computed_er,
                        "follower_count_at_post": f_at_post,
                        "is_sponsored": is_sponsored,
                        "data_source": DataSource.SYNTHETIC_DEMO.value,
                        "is_synthetic": True,
                        "quality_flags": json.dumps(quality_flags),
                    }
                )

    return (
        pd.DataFrame(creator_rows),
        pd.DataFrame(post_rows),
        pd.DataFrame(anomaly_eval_rows),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo dataset for HISAB SE.")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--output-dir", type=Path, default=BACKEND_ROOT / "data" / "processed")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    creators_df, posts_df, eval_df = generate_dataset(seed=args.seed)

    creators_path = args.output_dir / "synthetic_creators.csv"
    posts_path = args.output_dir / "synthetic_historical_posts.csv"
    eval_path = args.output_dir / "synthetic_anomaly_eval_labels.csv"

    creators_df.to_csv(creators_path, index=False)
    posts_df.to_csv(posts_path, index=False)
    eval_df.to_csv(eval_path, index=False)

    print(
        f"[SYNTHETIC DEMO] Generated {len(creators_df)} creators, "
        f"{len(posts_df)} historical posts (12 months), "
        f"{int(eval_df['is_injected_anomaly'].sum())} injected anomalous profiles."
    )
    print(f"Tier distribution:\n{creators_df['follower_tier'].value_counts().to_string()}")
    print(f"Saved:\n  - {creators_path}\n  - {posts_path}\n  - {eval_path} (eval-only, never loaded into DB)")


if __name__ == "__main__":
    main()
