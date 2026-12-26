"""Idempotent database seeder loading creators and historical posts CSVs."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from sqlalchemy import select

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.logging import configure_logging, get_logger
from app.database.models import Creator, HistoricalPost
from app.database.session import SessionLocal, init_db_tables

logger = get_logger(__name__)


def _parse_json_list(val) -> list[str]:
    if isinstance(val, list):
        return val
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    try:
        parsed = json.loads(str(val))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def seed_from_csv(creators_path: Path, posts_path: Path, *, create_tables: bool = False) -> tuple[int, int]:
    """Load creators and historical posts idempotently; returns (new_creators, new_posts)."""
    if create_tables:
        init_db_tables()

    creators_df = pd.read_csv(creators_path)
    posts_df = pd.read_csv(posts_path)

    new_creators = 0
    new_posts = 0

    with SessionLocal() as db:
        existing_handles = {
            row.handle: row.id for row in db.execute(select(Creator.handle, Creator.id)).all()
        }
        key_to_creator_id: dict[str, object] = {}

        for row in creators_df.to_dict(orient="records"):
            handle = str(row["handle"])
            if handle in existing_handles:
                key_to_creator_id[str(row["creator_key"])] = existing_handles[handle]
                continue

            creator = Creator(
                handle=handle,
                display_name=str(row["display_name"]),
                platform=str(row["platform"]),
                primary_category=str(row["primary_category"]),
                secondary_categories=_parse_json_list(row.get("secondary_categories")),
                language=str(row.get("language", "en")),
                region=str(row.get("region", "IN")),
                follower_count=int(row["follower_count"]),
                follower_tier=str(row["follower_tier"]),
                cost_per_post_inr=int(row["cost_per_post_inr"]),
                account_age_months=float(row.get("account_age_months", 24.0)),
                data_source=str(row.get("data_source", "synthetic_demo")),
                is_synthetic=bool(row.get("is_synthetic", True)),
            )
            db.add(creator)
            db.flush()
            existing_handles[handle] = creator.id
            key_to_creator_id[str(row["creator_key"])] = creator.id
            new_creators += 1

        db.commit()

        existing_post_ids = set(db.scalars(select(HistoricalPost.external_post_id)).all())
        batch: list[HistoricalPost] = []
        for row in posts_df.to_dict(orient="records"):
            ext_id = str(row["external_post_id"])
            if ext_id in existing_post_ids:
                continue
            creator_id = key_to_creator_id.get(str(row["creator_key"]))
            if creator_id is None:
                continue

            published_at = datetime.fromisoformat(str(row["published_at"]).replace("Z", "+00:00"))
            saves = None if pd.isna(row.get("saves")) else int(row["saves"])
            caption = None if pd.isna(row.get("caption")) else str(row["caption"])
            f_at_post = (
                None if pd.isna(row.get("follower_count_at_post")) else int(row["follower_count_at_post"])
            )

            batch.append(
                HistoricalPost(
                    creator_id=creator_id,
                    external_post_id=ext_id,
                    published_at=published_at,
                    topic=str(row["topic"]),
                    content_type=str(row.get("content_type", "reel")),
                    caption=caption,
                    hashtags=_parse_json_list(row.get("hashtags")),
                    views=int(row["views"]),
                    likes=int(row["likes"]),
                    comments=int(row["comments"]),
                    shares=int(row["shares"]),
                    saves=saves,
                    engagement_rate=float(row["engagement_rate"]),
                    follower_count_at_post=f_at_post,
                    is_sponsored=bool(row.get("is_sponsored", False)),
                    data_source=str(row.get("data_source", "synthetic_demo")),
                    is_synthetic=bool(row.get("is_synthetic", True)),
                    quality_flags=_parse_json_list(row.get("quality_flags")),
                )
            )
            existing_post_ids.add(ext_id)
            if len(batch) >= 2000:
                db.bulk_save_objects(batch)
                db.commit()
                new_posts += len(batch)
                batch.clear()

        if batch:
            db.bulk_save_objects(batch)
            db.commit()
            new_posts += len(batch)

    logger.info("Seed complete: inserted %s creators and %s posts.", new_creators, new_posts)
    return new_creators, new_posts


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Seed PostgreSQL/SQLite DB from processed CSVs.")
    parser.add_argument(
        "--creators-csv",
        type=Path,
        default=BACKEND_ROOT / "data" / "processed" / "synthetic_creators.csv",
    )
    parser.add_argument(
        "--posts-csv",
        type=Path,
        default=BACKEND_ROOT / "data" / "processed" / "synthetic_historical_posts.csv",
    )
    parser.add_argument("--create-tables", action="store_true")
    args = parser.parse_args()
    c, p = seed_from_csv(args.creators_csv, args.posts_csv, create_tables=args.create_tables)
    print(f"Seeded {c} new creators and {p} new historical posts.")


if __name__ == "__main__":
    main()
