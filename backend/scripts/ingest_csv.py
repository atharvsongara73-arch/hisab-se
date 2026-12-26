"""Optional real-dataset CSV validator and converter into HISAB SE canonical format.

Use this script when replacing synthetic demo data with licensed real-world datasets.
It audits missing values, enforces rate-card tier mapping, and labels imported records
`data_source="imported_dataset"` and `is_synthetic=False`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.constants import DataSource
from app.core.pricing import get_cost_per_post_inr, get_follower_tier

REQUIRED_CREATOR_COLS = {"handle", "display_name", "platform", "primary_category", "follower_count"}
REQUIRED_POST_COLS = {"handle", "external_post_id", "published_at", "topic", "views", "likes", "comments", "shares"}


def validate_and_normalize(creators_csv: Path, posts_csv: Path, output_dir: Path) -> None:
    creators = pd.read_csv(creators_csv)
    posts = pd.read_csv(posts_csv)

    missing_c = REQUIRED_CREATOR_COLS - set(creators.columns)
    missing_p = REQUIRED_POST_COLS - set(posts.columns)
    if missing_c:
        raise ValueError(f"Creators CSV missing required columns: {sorted(missing_c)}")
    if missing_p:
        raise ValueError(f"Posts CSV missing required columns: {sorted(missing_p)}")

    creators = creators.drop_duplicates(subset=["handle"]).copy()
    creators["follower_count"] = creators["follower_count"].fillna(0).astype(int).clip(lower=0)
    creators["follower_tier"] = creators["follower_count"].apply(lambda f: get_follower_tier(f).value)
    creators["cost_per_post_inr"] = creators["follower_count"].apply(get_cost_per_post_inr)
    creators["creator_key"] = [f"imp_{i + 1:05d}" for i in range(len(creators))]
    creators["secondary_categories"] = creators.get("secondary_categories", pd.Series(["[]"] * len(creators)))
    creators["language"] = creators.get("language", pd.Series(["en"] * len(creators))).fillna("en")
    creators["region"] = creators.get("region", pd.Series(["IN"] * len(creators))).fillna("IN")
    creators["account_age_months"] = creators.get("account_age_months", pd.Series([24.0] * len(creators))).fillna(24.0)
    creators["data_source"] = DataSource.IMPORTED_DATASET.value
    creators["is_synthetic"] = False

    handle_to_key = dict(zip(creators["handle"], creators["creator_key"]))
    posts = posts[posts["handle"].isin(handle_to_key)].drop_duplicates(subset=["external_post_id"]).copy()
    posts["creator_key"] = posts["handle"].map(handle_to_key)
    posts["published_at"] = pd.to_datetime(posts["published_at"], utc=True, errors="coerce")
    dropped_dates = int(posts["published_at"].isna().sum())
    posts = posts.dropna(subset=["published_at"]).copy()

    for col in ("views", "likes", "comments", "shares"):
        posts[col] = pd.to_numeric(posts[col], errors="coerce").fillna(0).astype(int).clip(lower=0)

    posts["engagement_rate"] = (
        (posts["likes"] + posts["comments"] + posts["shares"]) / posts["views"].clip(lower=1)
    ).round(6)
    posts["content_type"] = posts.get("content_type", pd.Series(["reel"] * len(posts))).fillna("reel")
    posts["caption"] = posts.get("caption", pd.Series([None] * len(posts)))
    posts["hashtags"] = posts.get("hashtags", pd.Series(["[]"] * len(posts))).fillna("[]")
    posts["saves"] = pd.to_numeric(posts.get("saves", pd.Series([None] * len(posts))), errors="coerce")
    posts["follower_count_at_post"] = pd.to_numeric(
        posts.get("follower_count_at_post", pd.Series([None] * len(posts))), errors="coerce"
    )
    posts["is_sponsored"] = posts.get("is_sponsored", pd.Series([False] * len(posts))).fillna(False).astype(bool)
    posts["data_source"] = DataSource.IMPORTED_DATASET.value
    posts["is_synthetic"] = False
    posts["quality_flags"] = posts.apply(
        lambda r: json.dumps(
            [
                flag
                for flag, cond in [
                    ("missing_caption", pd.isna(r["caption"])),
                    ("missing_saves", pd.isna(r["saves"])),
                    ("missing_follower_snapshot", pd.isna(r["follower_count_at_post"])),
                ]
                if cond
            ]
        ),
        axis=1,
    )
    posts["published_at"] = posts["published_at"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")

    output_dir.mkdir(parents=True, exist_ok=True)
    creators.to_csv(output_dir / "imported_creators.csv", index=False)
    posts.to_csv(output_dir / "imported_historical_posts.csv", index=False)

    print(f"Imported {len(creators)} creators and {len(posts)} posts (dropped {dropped_dates} invalid dates).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and normalize real-world CSV datasets.")
    parser.add_argument("--creators-csv", type=Path, required=True)
    parser.add_argument("--posts-csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=BACKEND_ROOT / "data" / "processed")
    args = parser.parse_args()
    validate_and_normalize(args.creators_csv, args.posts_csv, args.output_dir)


if __name__ == "__main__":
    main()
