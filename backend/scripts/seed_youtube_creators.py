"""Seed the SQLAlchemy `creators` table (and summary historical posts) from real YouTube data."""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, select

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.pricing import get_cost_per_post_inr, get_follower_tier
from app.database.base import Base
from app.database.models import Creator, HistoricalPost
from app.database.session import SessionLocal, engine

PARQUET_PATH = BACKEND_ROOT / "data" / "processed" / "youtube_videos.parquet"
DEPLOY_POSTS_PATH = BACKEND_ROOT.parent / "deploy" / "minimal_creator_posts.csv.gz"


def seed_youtube_creators(*, clear_synthetic: bool = True, max_posts_per_creator: int = 10) -> tuple[int, int]:
    if PARQUET_PATH.exists():
        df = pd.read_parquet(PARQUET_PATH)
    elif DEPLOY_POSTS_PATH.exists():
        df = pd.read_csv(DEPLOY_POSTS_PATH, compression="gzip")
    else:
        raise FileNotFoundError(f"Processed dataset not found at {PARQUET_PATH} or {DEPLOY_POSTS_PATH}.")
    df["channel_id"] = df["channel_id"].astype(str)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)

    titles_path = BACKEND_ROOT.parent / "deploy" / "channel_titles.json"
    titles_map: dict[str, str] = {}
    if titles_path.exists():
        import json as _json
        titles_map = _json.loads(titles_path.read_text(encoding="utf-8"))

    Base.metadata.create_all(bind=engine)
    db = SessionLocal()
    creators_added = 0
    posts_added = 0
    try:
        if clear_synthetic:
            db.execute(delete(HistoricalPost).where(HistoricalPost.data_source == "synthetic_demo"))
            db.execute(delete(Creator).where(Creator.is_synthetic.is_(True)))
            db.flush()

        for cid, grp in df.groupby("channel_id", sort=True):
            subs = int(grp["subscriber_count"].max())
            tier = get_follower_tier(subs).value
            cost = get_cost_per_post_inr(subs)
            niche = str(grp["query_niche"].iloc[0]) if "query_niche" in grp.columns else "gaming"
            span_days = float((grp["published_at"].max() - grp["published_at"].min()).total_seconds() / 86400.0)
            age_months = round(max(1.0, span_days / 30.44), 1)
            handle = str(cid)
            disp_name = str(titles_map.get(handle, "")).strip() or f"Channel {cid[-8:]} ({tier})"

            existing = db.scalar(select(Creator).where(Creator.handle == handle))
            if existing is None:
                creator = Creator(
                    id=uuid.uuid5(uuid.NAMESPACE_DNS, f"hisab-se.youtube.{cid}"),
                    handle=handle,
                    display_name=disp_name,
                    platform="youtube",
                    primary_category=niche,
                    secondary_categories=[],
                    language="hi-en",
                    region="IN",
                    follower_count=subs,
                    follower_tier=tier,
                    cost_per_post_inr=cost,
                    account_age_months=age_months,
                    data_source="youtube_api_v3",
                    is_synthetic=False,
                )
                db.add(creator)
                db.flush()
                creators_added += 1
            else:
                creator = existing
                creator.display_name = disp_name
                creator.follower_count = subs
                creator.follower_tier = tier
                creator.cost_per_post_inr = cost
                creator.platform = "youtube"
                creator.is_synthetic = False
                creator.data_source = "youtube_api_v3"

            # Keep latest posts for GET /api/creators aggregates (avg_views / post_count_history)
            recent = grp.sort_values("published_at", ascending=False).head(max_posts_per_creator)
            for row in recent.itertuples(index=False):
                ext_id = str(row.video_id)
                if db.scalar(select(HistoricalPost.id).where(HistoricalPost.external_post_id == ext_id)) is not None:
                    continue
                views = int(max(0, row.views))
                likes = int(row.likes) if pd.notna(row.likes) else 0
                comments = int(row.comments) if pd.notna(row.comments) else 0
                er = float((likes + comments) / max(views, 1))
                hp = HistoricalPost(
                    creator_id=creator.id,
                    external_post_id=ext_id,
                    published_at=row.published_at.to_pydatetime(),
                    topic=niche,
                    content_type="video",
                    caption=str(row.title or "")[:500],
                    hashtags=[],
                    views=views,
                    likes=likes,
                    comments=comments,
                    shares=0,
                    saves=0,
                    engagement_rate=round(er, 6),
                    follower_count_at_post=subs,
                    is_sponsored=False,
                    data_source="youtube_api_v3",
                    is_synthetic=False,
                    quality_flags=[],
                )
                db.add(hp)
                posts_added += 1

        db.commit()
    finally:
        db.close()
    return creators_added, posts_added


if __name__ == "__main__":
    c, p = seed_youtube_creators()
    print(f"Seeded {c} real YouTube creator(s) and {p} recent post row(s).")
