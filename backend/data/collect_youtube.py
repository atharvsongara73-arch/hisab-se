"""YouTube Data API v3 collector for HISAB SE (gaming & tech reviews, regionCode=IN).

Features:
- Reads YOUTUBE_API_KEY from environment (sent via X-Goog-Api-Key header; never logged or cached).
- Searches gaming & tech-review channels in India using diverse English and Hindi/Hinglish queries.
- Enforces configurable search-call cap (default 90 calls/day to stay under ~100/day / 10k quota).
- Caches EVERY API response on disk keyed by endpoint + canonical params (excluding credentials).
- Batches channels.list and videos.list in groups of 50; drops hidden subscriber counts.
- Fetches up to 150 recent uploads per channel via playlistItems.list.
- Parses ISO-8601 contentDetails.duration and excludes Shorts/videos <= 180 seconds (3 minutes).
- Keeps channels with 45+ qualifying videos spanning 12+ months (365+ days), selecting best 350
  covering all 5 follower bands with at least 15 channels at 1M+ subscribers.
- Logs every drop reason and saves structured Parquet + JSON collection report.

Usage:
  # 20-channel smoke test first
  python data/collect_youtube.py --smoke-test

  # Full 350-channel collection
  python data/collect_youtube.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from dotenv import load_dotenv

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.core.constants import FollowerTier
from app.core.logging import configure_logging, get_logger
from app.core.pricing import get_follower_tier

logger = get_logger(__name__)

ENV_FILE_PATH = BACKEND_ROOT / ".env"
PLACEHOLDER_EXACT = frozenset({"PASTE_YOUR_KEY_HERE", "YOUR_API_KEY_HERE", "CHANGEME"})
PLACEHOLDER_PREFIXES = ("PASTE_", "YOUR_", "CHANGE_ME", "<")


def load_and_validate_api_key(env_file: Path = ENV_FILE_PATH) -> str:
    """Load backend/.env via python-dotenv and reject missing or placeholder YOUTUBE_API_KEY.

    Never prints or logs the API key value.
    """
    load_dotenv(dotenv_path=env_file, override=False)
    raw = os.getenv("YOUTUBE_API_KEY", "").strip()
    upper = raw.upper()
    if (
        not raw
        or upper in PLACEHOLDER_EXACT
        or any(upper.startswith(prefix) for prefix in PLACEHOLDER_PREFIXES)
    ):
        raise SystemExit(
            f"ERROR: YOUTUBE_API_KEY is not configured in environment or {env_file}. "
            "Replace the placeholder 'PASTE_YOUR_KEY_HERE' in backend/.env with your "
            "YouTube Data API v3 key (never commit backend/.env) and retry."
        )
    return raw

YOUTUBE_API_BASE = "https://www.googleapis.com/youtube/v3"
QUOTA_COST = {
    "search": 100,
    "channels": 1,
    "playlistItems": 1,
    "videos": 1,
}

# Diverse English + Hindi/Hinglish queries across tech reviews & gaming (<= ~44 calls for page 1,
# up to ~88 calls with 2 pages — safely under ~100 search.list calls/day).
DEFAULT_QUERIES: list[tuple[str, str]] = [
    # Tech reviews (English)
    ("tech_reviews", "India tech review channel"),
    ("tech_reviews", "smartphone unboxing review India"),
    ("tech_reviews", "laptop review India"),
    ("tech_reviews", "budget phone review India"),
    ("tech_reviews", "PC build India"),
    ("tech_reviews", "headphones earbuds review India"),
    ("tech_reviews", "gaming laptop review India"),
    ("tech_reviews", "smartwatch camera review India"),
    ("tech_reviews", "tablet gadget review India"),
    ("tech_reviews", "best tech under 20000 India"),
    # Tech reviews (Hindi / Hinglish)
    ("tech_reviews", "best phone under 15000 Hindi"),
    ("tech_reviews", "tech review Hindi"),
    ("tech_reviews", "mobile unboxing Hindi"),
    ("tech_reviews", "laptop review Hindi"),
    ("tech_reviews", "gadget review Hindi"),
    ("tech_reviews", "टेक रिव्यू हिंदी"),
    ("tech_reviews", "मोबाइल अनबॉक्सिंग हिंदी"),
    ("tech_reviews", "स्मार्टफोन रिव्यू इंडिया"),
    # Gaming (English)
    ("gaming", "Indian gaming channel"),
    ("gaming", "BGMI gameplay India"),
    ("gaming", "Valorant India gameplay"),
    ("gaming", "Minecraft India gameplay"),
    ("gaming", "GTA 5 India gameplay"),
    ("gaming", "Free Fire India gameplay"),
    ("gaming", "COD Mobile India gameplay"),
    ("gaming", "PC gaming walkthrough India"),
    ("gaming", "Indian esports channel"),
    ("gaming", "indie horror game India"),
    # Gaming (Hindi / Hinglish)
    ("gaming", "gaming channel Hindi"),
    ("gaming", "BGMI Hindi gameplay"),
    ("gaming", "GTA 5 Hindi funny gameplay"),
    ("gaming", "Minecraft Hindi survival"),
    ("gaming", "Free Fire Hindi pro"),
    ("gaming", "pc game Hindi walkthrough"),
    ("gaming", "गेमिंग चैनल हिंदी"),
    ("gaming", "बीजीएमआई गेमप्ले हिंदी"),
    # Tier-diversifying long-tail queries (helps fill nano/micro/mid/macro alongside 1M+)
    ("tech_reviews", "small tech reviewer India"),
    ("tech_reviews", "honest gadget review India"),
    ("gaming", "new Indian gamer walkthrough"),
    ("gaming", "mobile gaming review Hindi"),
    ("tech_reviews", "mechanical keyboard desk setup India"),
    ("tech_reviews", "audio DAC mic review India"),
    ("gaming", "CS2 esports analysis India"),
    ("gaming", "strategy game review India"),
]

# Target band minimums/caps to guarantee all 5 bands in best 350 with >= 15 mega (1M+) channels
BAND_TARGETS: dict[str, tuple[int, int]] = {
    FollowerTier.NANO.value: (25, 70),      # <10k
    FollowerTier.MICRO.value: (45, 95),     # 10k-49,999
    FollowerTier.MID.value: (50, 95),       # 50k-249,999
    FollowerTier.MACRO.value: (35, 75),     # 250k-999,999
    FollowerTier.MEGA.value: (15, 50),      # 1M+ (at least 15!)
}

ISO_DURATION_RE = re.compile(
    r"^P(?:(?P<days>\d+)D)?(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+)S)?)?$"
)
HASHTAG_RE = re.compile(r"#([A-Za-z0-9_]+)")


def parse_iso8601_duration_seconds(duration: str | None) -> int:
    """Parse YouTube ISO-8601 duration (e.g. PT12M34S, PT1H2M) into integer seconds."""
    if not duration or not isinstance(duration, str):
        return 0
    match = ISO_DURATION_RE.match(duration.strip())
    if not match:
        return 0
    days = int(match.group("days") or 0)
    hours = int(match.group("hours") or 0)
    minutes = int(match.group("minutes") or 0)
    seconds = int(match.group("seconds") or 0)
    return days * 86400 + hours * 3600 + minutes * 60 + seconds


def extract_hashtags(title: str | None, description: str | None = None) -> list[str]:
    """Extract unique lowercase hashtags from title and description."""
    text = f"{title or ''} {description or ''}"
    seen: list[str] = []
    for tag in HASHTAG_RE.findall(text):
        low = f"#{tag.lower()}"
        if low not in seen:
            seen.append(low)
    return seen


def _canonical_cache_path(cache_dir: Path, endpoint: str, params: dict[str, Any]) -> Path:
    canonical = json.dumps(
        {"endpoint": endpoint, "params": {k: params[k] for k in sorted(params)}},
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return cache_dir / endpoint / f"{digest}.json"


class YouTubeAPIClient:
    """Quota-aware, disk-cached YouTube Data API v3 HTTP client."""

    def __init__(
        self,
        api_key: str,
        cache_dir: Path,
        *,
        max_search_calls: int = 90,
        max_quota_units: int = 9500,
        timeout_seconds: float = 20.0,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("YOUTUBE_API_KEY is missing or empty.")
        self._api_key = api_key.strip()
        self.cache_dir = cache_dir
        self.max_search_calls = max_search_calls
        self.max_quota_units = max_quota_units
        self.client = httpx.Client(
            base_url=YOUTUBE_API_BASE,
            timeout=timeout_seconds,
            headers={"X-Goog-Api-Key": self._api_key, "Accept": "application/json"},
        )
        self.search_calls_made = 0
        self.live_calls = Counter()
        self.cache_hits = Counter()
        self.quota_units_spent = 0

    def close(self) -> None:
        self.client.close()

    def get(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any] | None:
        """Fetch endpoint with disk caching and strict quota guard."""
        cache_path = _canonical_cache_path(self.cache_dir, endpoint, params)
        if cache_path.exists():
            self.cache_hits[endpoint] += 1
            return json.loads(cache_path.read_text(encoding="utf-8"))

        cost = QUOTA_COST.get(endpoint, 1)
        if endpoint == "search" and self.search_calls_made >= self.max_search_calls:
            logger.warning("Reached max_search_calls (%s); skipping search call.", self.max_search_calls)
            return None
        if self.quota_units_spent + cost > self.max_quota_units:
            logger.warning("Reached max_quota_units (%s); skipping %s call.", self.max_quota_units, endpoint)
            return None

        # Simple retry with backoff on transient 429/5xx
        for attempt in range(3):
            resp = self.client.get(f"/{endpoint}", params=params)
            if resp.status_code == 200:
                payload = resp.json()
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                # Persist only API response data (never headers/API key)
                cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
                self.live_calls[endpoint] += 1
                if endpoint == "search":
                    self.search_calls_made += 1
                self.quota_units_spent += cost
                return payload
            if resp.status_code == 404:
                return {"items": []}
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.5 * (2**attempt))
                continue
            body_preview = resp.text[:400]
            if resp.status_code == 403 and "quotaExceeded" in body_preview:
                raise RuntimeError("YouTube Data API daily quota exceeded (HTTP 403 quotaExceeded).")
            raise RuntimeError(f"YouTube API {endpoint} failed ({resp.status_code}): {body_preview}")
        return None


def discover_channel_ids(
    yt: YouTubeAPIClient,
    queries: list[tuple[str, str]],
    *,
    pages_per_query: int = 2,
    target_pool_size: int = 650,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run search.list breadth-first across English & Hindi queries; return {channel_id: niche}."""
    channel_niche: dict[str, str] = {}
    queries_executed = 0
    next_tokens: list[str | None] = [None] * len(queries)

    for page_idx in range(pages_per_query):
        for q_idx, (niche, query) in enumerate(queries):
            if page_idx > 0 and len(channel_niche) >= target_pool_size:
                break
            page_token = next_tokens[q_idx]
            if page_idx > 0 and not page_token:
                continue

            params: dict[str, Any] = {
                "part": "snippet",
                "type": "channel",
                "regionCode": "IN",
                "maxResults": 50,
                "q": query,
            }
            if page_token:
                params["pageToken"] = page_token
            data = yt.get("search", params)
            if data is None:
                # Quota/search-call cap reached; stop cleanly.
                next_tokens = [None] * len(queries)
                break
            queries_executed += 1
            for item in data.get("items", []):
                cid = (item.get("id") or {}).get("channelId")
                if cid and cid not in channel_niche:
                    channel_niche[cid] = niche
            next_tokens[q_idx] = data.get("nextPageToken")

    stats = {
        "queries_executed": queries_executed,
        "unique_channels_discovered": len(channel_niche),
        "niche_breakdown": dict(Counter(channel_niche.values())),
    }
    logger.info("Channel discovery complete: %s", stats)
    return channel_niche, stats


def fetch_channels_metadata(
    yt: YouTubeAPIClient,
    channel_ids: list[str],
    channel_niche: dict[str, str],
) -> tuple[list[dict[str, Any]], Counter]:
    """Fetch channels.list in batches of 50 and drop hidden subscriber counts / missing playlists."""
    kept: list[dict[str, Any]] = []
    drops = Counter()

    for i in range(0, len(channel_ids), 50):
        batch = channel_ids[i : i + 50]
        data = yt.get(
            "channels",
            {
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(batch),
                "maxResults": 50,
            },
        )
        if not data:
            break
        returned_ids = set()
        for item in data.get("items", []):
            cid = item.get("id")
            returned_ids.add(cid)
            stats = item.get("statistics") or {}
            if stats.get("hiddenSubscriberCount") is True:
                drops["hidden_subscriber_count"] += 1
                continue
            sub_raw = stats.get("subscriberCount")
            if sub_raw is None:
                drops["missing_subscriber_count"] += 1
                continue
            uploads_playlist = (
                ((item.get("contentDetails") or {}).get("relatedPlaylists") or {}).get("uploads")
            )
            if not uploads_playlist:
                drops["missing_uploads_playlist"] += 1
                continue
            sub_count = int(sub_raw)
            tier = get_follower_tier(sub_count).value
            kept.append(
                {
                    "channel_id": cid,
                    "channel_title": (item.get("snippet") or {}).get("title", ""),
                    "subscriber_count": sub_count,
                    "follower_tier": tier,
                    "uploads_playlist_id": uploads_playlist,
                    "query_niche": channel_niche.get(cid, "unknown"),
                    "total_video_count_api": int(stats.get("videoCount", 0) or 0),
                }
            )
        missing_in_resp = len(set(batch) - returned_ids)
        if missing_in_resp:
            drops["channel_not_returned_by_api"] += missing_in_resp

    return kept, drops


def fetch_channel_videos(
    yt: YouTubeAPIClient,
    channel: dict[str, Any],
    *,
    collected_at: datetime,
    max_uploads: int = 150,
    min_duration_seconds: int = 180,
) -> tuple[list[dict[str, Any]], Counter]:
    """Fetch up to 150 recent uploads via playlistItems.list + videos.list (batches of 50)."""
    drops = Counter()
    video_ids: list[str] = []
    page_token: str | None = None

    while len(video_ids) < max_uploads:
        page_size = min(50, max_uploads - len(video_ids))
        params: dict[str, Any] = {
            "part": "contentDetails",
            "playlistId": channel["uploads_playlist_id"],
            "maxResults": page_size,
        }
        if page_token:
            params["pageToken"] = page_token
        data = yt.get("playlistItems", params)
        if not data:
            break
        items = data.get("items", [])
        if not items:
            break
        for it in items:
            vid = (it.get("contentDetails") or {}).get("videoId")
            if vid:
                video_ids.append(vid)
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    video_ids = list(dict.fromkeys(video_ids))[:max_uploads]
    if not video_ids:
        return [], drops

    rows: list[dict[str, Any]] = []
    for i in range(0, len(video_ids), 50):
        batch = video_ids[i : i + 50]
        vdata = yt.get(
            "videos",
            {
                "part": "snippet,statistics,contentDetails",
                "id": ",".join(batch),
                "maxResults": 50,
            },
        )
        if not vdata:
            break
        for v in vdata.get("items", []):
            vid = v.get("id")
            cd = v.get("contentDetails") or {}
            duration_sec = parse_iso8601_duration_seconds(cd.get("duration"))
            if duration_sec == 0:
                drops["video_zero_or_live_duration"] += 1
                continue
            if duration_sec <= min_duration_seconds:
                drops["video_short_le_3min"] += 1
                continue

            snip = v.get("snippet") or {}
            pub_raw = snip.get("publishedAt")
            if not pub_raw:
                drops["video_missing_published_at"] += 1
                continue

            stats = v.get("statistics") or {}
            if "viewCount" not in stats or stats.get("viewCount") is None:
                drops["video_missing_views"] += 1
                continue

            title = snip.get("title") or ""
            description = snip.get("description") or ""
            tags = [str(t) for t in (snip.get("tags") or [])]
            hashtags = extract_hashtags(title, description)

            likes = int(stats["likeCount"]) if stats.get("likeCount") is not None else pd.NA
            comments = int(stats["commentCount"]) if stats.get("commentCount") is not None else pd.NA

            rows.append(
                {
                    "channel_id": channel["channel_id"],
                    "subscriber_count": int(channel["subscriber_count"]),
                    "follower_tier": channel["follower_tier"],
                    "query_niche": channel["query_niche"],
                    "video_id": str(vid),
                    "published_at": pd.to_datetime(pub_raw, utc=True),
                    "title": title,
                    "tags": tags,
                    "hashtags": hashtags,
                    "duration_seconds": duration_sec,
                    "views": int(stats["viewCount"]),
                    "likes": likes,
                    "comments": comments,
                    "collected_at": collected_at,
                }
            )

    return rows, drops


def select_best_channels(
    qualifying_meta: list[dict[str, Any]],
    *,
    target_total: int = 350,
    min_mega: int = 15,
) -> tuple[list[dict[str, Any]], int]:
    """Select best `target_total` channels balanced across all 5 bands with >= `min_mega` at 1M+."""
    by_tier: dict[str, list[dict[str, Any]]] = {t.value: [] for t in FollowerTier}
    for ch in qualifying_meta:
        by_tier[ch["follower_tier"]].append(ch)

    for tier_list in by_tier.values():
        tier_list.sort(key=lambda c: (c["qualifying_videos"], c["span_days"]), reverse=True)

    selected: list[dict[str, Any]] = []
    selected_ids: set[str] = set()

    # Pass 1: secure band minimums (mega minimum strictly respected)
    for tier_name, (band_min, _band_max) in BAND_TARGETS.items():
        needed = min_mega if tier_name == FollowerTier.MEGA.value else band_min
        for ch in by_tier[tier_name][:needed]:
            if ch["channel_id"] not in selected_ids:
                selected.append(ch)
                selected_ids.add(ch["channel_id"])

    # Pass 2: fill up to band caps
    for tier_name, (_band_min, band_max) in BAND_TARGETS.items():
        current_count = sum(1 for c in selected if c["follower_tier"] == tier_name)
        for ch in by_tier[tier_name]:
            if len(selected) >= target_total or current_count >= band_max:
                break
            if ch["channel_id"] not in selected_ids:
                selected.append(ch)
                selected_ids.add(ch["channel_id"])
                current_count += 1

    # Pass 3: fill any remaining slots with highest-quality leftovers
    if len(selected) < target_total:
        leftovers = [c for c in qualifying_meta if c["channel_id"] not in selected_ids]
        leftovers.sort(key=lambda c: (c["qualifying_videos"], c["span_days"]), reverse=True)
        for ch in leftovers[: target_total - len(selected)]:
            selected.append(ch)
            selected_ids.add(ch["channel_id"])

    dropped_overflow = max(0, len(qualifying_meta) - len(selected))
    return selected, dropped_overflow


def run_collection(args: argparse.Namespace) -> None:
    api_key = load_and_validate_api_key(args.env_file)

    collected_at = datetime.now(UTC)
    yt = YouTubeAPIClient(
        api_key=api_key,
        cache_dir=args.cache_dir,
        max_search_calls=args.max_search_calls,
        max_quota_units=args.max_quota_units,
    )
    try:
        queries = DEFAULT_QUERIES[:10] if args.smoke_test else DEFAULT_QUERIES
        pages = 1 if args.smoke_test else args.pages_per_query
        target_pool = 60 if args.smoke_test else args.target_pool

        channel_niche, discovery_stats = discover_channel_ids(
            yt,
            queries,
            pages_per_query=pages,
            target_pool_size=target_pool,
        )
        all_ids = list(channel_niche.keys())
        meta_list, channel_drops = fetch_channels_metadata(yt, all_ids, channel_niche)

        if args.smoke_test and meta_list:
            # Spread smoke test across subscriber bands when available
            meta_list.sort(key=lambda c: c["subscriber_count"], reverse=True)
            step = max(1, len(meta_list) // 20)
            meta_list = meta_list[::step][:20]

        qualifying_meta: list[dict[str, Any]] = []
        videos_by_channel: dict[str, list[dict[str, Any]]] = {}
        video_drops = Counter()
        checked_video_counts: list[int] = []

        for ch in meta_list:
            if ch.get("total_video_count_api", 0) < args.min_videos_per_channel:
                channel_drops[f"total_api_videos_under_{args.min_videos_per_channel}"] += 1
                checked_video_counts.append(0)
                continue

            v_rows, v_drop = fetch_channel_videos(
                yt,
                ch,
                collected_at=collected_at,
                max_uploads=args.max_uploads,
                min_duration_seconds=args.min_duration_seconds,
            )
            video_drops.update(v_drop)
            checked_video_counts.append(len(v_rows))

            if len(v_rows) < args.min_videos_per_channel:
                channel_drops[f"fewer_than_{args.min_videos_per_channel}_qualifying_videos"] += 1
                continue

            dates = [r["published_at"] for r in v_rows]
            span_days = (max(dates) - min(dates)).days
            if span_days < args.min_span_days:
                channel_drops[f"span_under_{args.min_span_days}_days"] += 1
                continue

            ch_info = dict(ch)
            ch_info["qualifying_videos"] = len(v_rows)
            ch_info["span_days"] = span_days
            qualifying_meta.append(ch_info)
            videos_by_channel[ch["channel_id"]] = v_rows

        if args.smoke_test:
            selected = qualifying_meta
            dropped_overflow = 0
        else:
            selected, dropped_overflow = select_best_channels(
                qualifying_meta, target_total=args.target_channels, min_mega=15
            )
            if dropped_overflow:
                channel_drops["overflow_beyond_best_350"] += dropped_overflow

        final_rows = [
            row for ch in selected for row in videos_by_channel[ch["channel_id"]]
        ]
        df = pd.DataFrame(final_rows)
        if not df.empty:
            df["likes"] = pd.array(df["likes"], dtype="Int64")
            df["comments"] = pd.array(df["comments"], dtype="Int64")
            df["views"] = df["views"].astype("int64")
            df["subscriber_count"] = df["subscriber_count"].astype("int64")
            df["duration_seconds"] = df["duration_seconds"].astype("int64")

        out_path = (
            args.output_dir / "youtube_smoke_20.parquet"
            if args.smoke_test
            else args.output_dir / "youtube_videos.parquet"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path, index=False)

        tier_counts = dict(Counter(ch["follower_tier"] for ch in selected))
        checked_tier_counts = dict(Counter(ch["follower_tier"] for ch in meta_list))
        saved_counts = [ch["qualifying_videos"] for ch in selected]

        def _summary_stats(vals: list[int]) -> dict[str, float | int | None]:
            if not vals:
                return {"min": None, "median": None, "mean": None, "max": None}
            s = pd.Series(vals, dtype=float)
            return {
                "min": int(s.min()),
                "median": round(float(s.median()), 1),
                "mean": round(float(s.mean()), 1),
                "max": int(s.max()),
            }

        report = {
            "collected_at": collected_at.isoformat(),
            "smoke_test": bool(args.smoke_test),
            "output_parquet": str(out_path),
            "discovery": discovery_stats,
            "channels_after_metadata_filter": len(meta_list),
            "checked_tier_counts": checked_tier_counts,
            "channels_qualifying_45v_12m": len(qualifying_meta),
            "channels_selected": len(selected),
            "tier_counts": tier_counts,
            "videos_per_channel_checked": _summary_stats(checked_video_counts),
            "videos_per_channel_saved": _summary_stats(saved_counts),
            "total_videos_saved": int(len(df)),
            "date_min": df["published_at"].min().isoformat() if not df.empty else None,
            "date_max": df["published_at"].max().isoformat() if not df.empty else None,
            "date_span_days": (
                int((df["published_at"].max() - df["published_at"].min()).days)
                if not df.empty
                else None
            ),
            "missing_likes": int(df["likes"].isna().sum()) if not df.empty else 0,
            "missing_comments": int(df["comments"].isna().sum()) if not df.empty else 0,
            "channel_drops": dict(channel_drops),
            "video_drops": dict(video_drops),
            "api_usage": {
                "live_calls": dict(yt.live_calls),
                "cache_hits": dict(yt.cache_hits),
                "search_calls_made": yt.search_calls_made,
                "quota_units_spent": yt.quota_units_spent,
            },
        }
        report_name = "collection_smoke_report.json" if args.smoke_test else "collection_report.json"
        report_path = args.output_dir.parent / report_name
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

        print(json.dumps(report, indent=2))
    finally:
        yt.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect Indian gaming & tech-review YouTube data.")
    parser.add_argument("--smoke-test", action="store_true", help="Test pipeline on ~20 channels.")
    parser.add_argument("--env-file", type=Path, default=ENV_FILE_PATH)
    parser.add_argument("--target-pool", type=int, default=1400)
    parser.add_argument("--target-channels", type=int, default=350)
    parser.add_argument("--pages-per-query", type=int, default=1)
    parser.add_argument("--max-search-calls", type=int, default=65)
    parser.add_argument("--max-quota-units", type=int, default=9500)
    parser.add_argument("--max-uploads", type=int, default=150)
    parser.add_argument("--min-duration-seconds", type=int, default=180)
    parser.add_argument("--min-videos-per-channel", type=int, default=45)
    parser.add_argument("--min-span-days", type=int, default=365)
    parser.add_argument("--cache-dir", type=Path, default=BACKEND_ROOT / "data" / "cache" / "youtube")
    parser.add_argument("--output-dir", type=Path, default=BACKEND_ROOT / "data" / "processed")
    return parser


if __name__ == "__main__":
    configure_logging()
    run_collection(build_parser().parse_args())
