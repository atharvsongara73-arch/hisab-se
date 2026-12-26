"""Shared pytest fixtures for unit and integration tests."""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import app.database.models  # noqa: F401
from app.api.deps import get_db
from app.database.base import Base
from app.database.models import Creator, HistoricalPost
from app.main import create_app


@pytest.fixture(scope="session")
def synthetic_csv_dfs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    proc = BACKEND_ROOT / "data" / "processed"
    creators = pd.read_csv(proc / "synthetic_creators.csv")
    posts = pd.read_csv(proc / "synthetic_historical_posts.csv")
    eval_labels = pd.read_csv(proc / "synthetic_anomaly_eval_labels.csv")
    return creators, posts, eval_labels


@pytest.fixture()
def test_db_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fks(dbapi_conn, _rec) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def seeded_db_session(test_db_engine, synthetic_csv_dfs):
    """Seed a representative 60-creator slice across all 5 tiers for fast API integration tests."""
    creators_df, posts_df, _ = synthetic_csv_dfs
    sampled_parts = []
    for _tier, grp in creators_df.groupby("follower_tier"):
        sampled_parts.append(grp.head(12))
    sub_creators = pd.concat(sampled_parts, ignore_index=True)
    kept_keys = set(sub_creators["creator_key"])
    sub_posts = posts_df[posts_df["creator_key"].isin(kept_keys)].copy()

    TestingSession = sessionmaker(bind=test_db_engine, autoflush=False, autocommit=False)
    db = TestingSession()
    key_to_id = {}
    for row in sub_creators.to_dict(orient="records"):
        c = Creator(
            handle=str(row["handle"]),
            display_name=str(row["display_name"]),
            platform=str(row["platform"]),
            primary_category=str(row["primary_category"]),
            secondary_categories=json.loads(str(row["secondary_categories"])),
            language=str(row["language"]),
            region=str(row["region"]),
            follower_count=int(row["follower_count"]),
            follower_tier=str(row["follower_tier"]),
            cost_per_post_inr=int(row["cost_per_post_inr"]),
            account_age_months=float(row["account_age_months"]),
            data_source=str(row["data_source"]),
            is_synthetic=bool(row["is_synthetic"]),
        )
        db.add(c)
        db.flush()
        key_to_id[str(row["creator_key"])] = c.id

    db.commit()

    post_objs = []
    for row in sub_posts.to_dict(orient="records"):
        post_objs.append(
            HistoricalPost(
                creator_id=key_to_id[str(row["creator_key"])],
                external_post_id=str(row["external_post_id"]),
                published_at=datetime.fromisoformat(str(row["published_at"]).replace("Z", "+00:00")),
                topic=str(row["topic"]),
                content_type=str(row["content_type"]),
                caption=None if pd.isna(row["caption"]) else str(row["caption"]),
                hashtags=json.loads(str(row["hashtags"])),
                views=int(row["views"]),
                likes=int(row["likes"]),
                comments=int(row["comments"]),
                shares=int(row["shares"]),
                saves=None if pd.isna(row["saves"]) else int(row["saves"]),
                engagement_rate=float(row["engagement_rate"]),
                follower_count_at_post=(
                    None
                    if pd.isna(row["follower_count_at_post"])
                    else int(row["follower_count_at_post"])
                ),
                is_sponsored=bool(row["is_sponsored"]),
                data_source=str(row["data_source"]),
                is_synthetic=bool(row["is_synthetic"]),
                quality_flags=json.loads(str(row["quality_flags"])),
            )
        )
    db.bulk_save_objects(post_objs)
    db.commit()

    try:
        yield db
    finally:
        db.close()


@pytest.fixture()
def api_client(seeded_db_session):
    """FastAPI TestClient decoupled from ML modules, backed by in-memory SQLite."""
    app = create_app()

    def _override_get_db():
        try:
            yield seeded_db_session
        finally:
            pass

    app.dependency_overrides[get_db] = _override_get_db
    client = TestClient(app)
    yield client
    app.dependency_overrides.clear()
