# HISAB SE — Data Note (`DATA_NOTE.md`)

> **Collection Status:** Real YouTube Data API v3 collection completed on `2026-12-25T23:53:33Z` via [`collect_youtube.py`](./collect_youtube.py) and saved to `data/processed/youtube_videos.parquet` (`data/collection_report.json`). The earlier `data/processed/synthetic_*.csv` files are explicitly labeled synthetic dev artifacts only and are **not** used in offline YouTube evaluation.

## 1. Source & Scope

- **Source:** Official **YouTube Data API v3** (`https://www.googleapis.com/youtube/v3`), authenticated via `YOUTUBE_API_KEY` passed in the `X-Goog-Api-Key` HTTP header (never logged, committed, or written to disk cache).
- **Geography & Niches:** `regionCode=IN`, targeting **gaming** and **tech reviews** using 44 English, Hindi, and Hinglish `search.list` queries.
- **Endpoints & Quota Budget:**
  - `search.list` (100 units/call, capped at `--max-search-calls 90` to stay under ~100/day).
  - `channels.list` in batches of 50 (1 unit/call) — drops hidden subscriber counts.
  - `playlistItems.list` up to 150 recent uploads/channel (1 unit/call).
  - `videos.list` in batches of 50 including `contentDetails.duration` (1 unit/call).
  - Every API JSON response is cached under `data/cache/youtube/` so repeat runs consume zero quota.

## 2. Terms & Compliance

- Subject to **YouTube API Services Terms of Service** and **Google Developer Policies**.
- Only public channel and video metadata (`channel_id`, `subscriber_count`, `video_id`, `published_at`, `title`, `tags`, `hashtags`, `duration_seconds`, `views`, `likes`, `comments`, `collected_at`) are stored.
- Raw HTML scraping is **not** used. Respect YouTube's data refresh/deletion requirements when distributing or retaining collected datasets outside hackathon evaluation.
- API keys must remain in environment variables / secret stores only.

## 3. Target Dataset Size & Filtering Rules

| Criterion | Rule |
| --- | --- |
| Discovery pool | `600+` deduplicated Indian gaming & tech-review channels (`--target-pool 650`) |
| Hidden subscribers | Dropped (`hiddenSubscriberCount == true`) |
| Shorts & live exclusion | Only videos with `duration_seconds > 180` (strictly > 3 minutes) kept |
| Channel history | `45+` qualifying videos spanning `12+ months` (`>= 365` days) |
| Final selected panel | Best `350` channels across all 5 follower bands (`<10k`, `10k-49,999`, `50k-249,999`, `250k-999,999`, `1M+`), **at least `15` channels at `1M+`** |
| Parquet output | `data/processed/youtube_videos.parquet` (`youtube_smoke_20.parquet` for `--smoke-test`) |
| Drop audit log | `data/collection_report.json` (counts every dropped channel & video by reason) |

### Actual Collected Stats (`data/processed/youtube_videos.parquet`)
- **Collection timestamp (`collected_at`):** `2026-12-25T23:53:33.184748+00:00`
- **Discovery pool:** `1,744` unique channels from `44` English & Hindi `search.list` queries (`tech_reviews: 885`, `gaming: 859`); all responses cached under `data/cache/youtube/` (`44` search, `35` channels, `2,316` playlistItems, `2,316` videos across initial + resumed passes).
- **Qualifying & saved channels:** **`307` channels** (43 below the 350 ceiling after filtering; additional page-2 search calls can top up on the next quota window without re-fetching cached channels).
- **Follower band counts (`307` channels):** `nano (<10k): 80`, `micro (10k–49,999): 32`, `mid (50k–249,999): 51`, `macro (250k–999,999): 48`, `mega (1M+): 96`.
- **Total videos saved (`> 3 min`, excluding Shorts):** **`32,542` videos** (`min=45`, `median=108.0`, `mean=106.0`, `max=150` per channel).
- **Date range (`published_at`):** `2014-07-06T13:44:00+00:00` to `2026-12-25T18:40:46+00:00` (`4,555` days).
- **Missing values preserved as `NULL` (`Int64`):** `likes` missing on `1,000` videos (`3.07%`), `comments` missing on `266` videos (`0.82%`).
- **Drops audited (`data/collection_report.json`):**
  - Channels dropped: `total_api_videos_under_45 = 907`, `fewer_than_45_qualifying_videos = 293`, `span_under_365_days = 237`.
  - Videos dropped: `video_short_le_3min = 48,109`, `video_zero_or_live_duration = 218`.
- **Smoke test (20 channels):** `youtube_smoke_20.parquet` (`6 / 20` qualified, `607` videos saved, `2022-03-06` to `2026-12-23`, `462` Shorts/<=3m videos dropped).
- **Split row counts (`maturity_cutoff = 2026-11-25T23:53:33Z`, `unseen_creators.json = 31` creators, seed `2027`):** `train_seen = 25,211`, `tuning_seen = 1,419` (`182` creators), `test_all = 1,751` (`198` creators: `test_seen = 1,583` / `181`, `test_unseen = 168` / `17`), `immature_excluded = 1,017`.

## 4. Schema

| Column | Type | Notes |
| --- | --- | --- |
| `channel_id` | string | YouTube channel ID |
| `subscriber_count` | int64 | **Snapshot at `collected_at` only — NEVER a model input** |
| `follower_tier` | string | Derived band (`nano`, `micro`, `mid`, `macro`, `mega`) |
| `query_niche` | string | Discovery niche (`tech_reviews` / `gaming`) |
| `video_id` | string | YouTube video ID |
| `published_at` | timestamp (UTC) | Video publish timestamp |
| `title` | string | Video title |
| `tags` | list<string> | YouTube creator tags |
| `hashtags` | list<string> | Extracted lowercase `#hashtags` from title/description |
| `duration_seconds` | int64 | Parsed from ISO-8601 `contentDetails.duration` (`> 180`) |
| `views` | int64 | Snapshot view count at `collected_at` (result measure) |
| `likes` | Int64 (nullable) | Nullable when creator disables likes |
| `comments` | Int64 (nullable) | Nullable when creator disables comments |
| `collected_at` | timestamp (UTC) | API collection timestamp |

## 5. Evaluation Splits & Known Gaps / Limitations

### Temporal Split & Maturity Cutoff (Locked)
- Because all videos are collected at one snapshot date (`collected_at`), videos newer than **`collected_at - 30 days`** are excluded from evaluation splits so every measured post has 30+ days to mature.
- **Random seed for unseen creators:** `2027`
- **Creator counts:** `307` total qualifying creators = **`276` seen creators** + **`31` unseen creators** (`10%`, persisted in `data/unseen_creators.json`, excluded from `train` and `tuning`).

| Split | Date Window (UTC) | Creators | Videos |
| --- | --- | --- | ---: |
| `train_seen` | `< 2026-08-05T23:53:33.184748+00:00` (train end: `2026-08-05T23:53:33Z`, exclusive) | seen only (subset of `276`) | `25,211` |
| `tuning_seen` | `2026-08-05T23:53:33.184748+00:00` to `< 2026-09-30T23:53:33.184748+00:00` (8 weeks) | seen only (`182` active with valid targets) | `1,419` |
| `final_test` (`test_all`) | `2026-09-30T23:53:33.184748+00:00` to `<= 2026-11-25T23:53:33.184748+00:00` (8 weeks) | `198` active (`181` seen, `17` unseen) | `1,751` (`1,583` seen + `168` unseen) |
| `immature_excluded` | `> 2026-11-25T23:53:33.184748+00:00` (`collected_at - 30d` to `collected_at`) | all creators | `1,017` |

- **Unseen creator list size:** `31` (`data/unseen_creators.json`, `seed=2027`, excluded from training & tuning).

### Known Gaps & Biases
1. **Single-snapshot `subscriber_count`:** Reflects channel size at collection time, not historical size on each past `published_at`. Therefore `subscriber_count` is strictly banned from ML features and used only for rate-card bucketing and the offline "most-followed" benchmark baseline.
2. **Survivorship & deletion bias:** Deleted, private, or unlisted videos are invisible to the API.
3. **Shorts exclusion:** Filtering `duration_seconds > 180` focuses on long-form gaming & tech review content; Shorts behavior differs materially and is excluded by design.
4. **Search discovery bias:** `search.list` favors active/popular channels; diverse English/Hindi long-tail queries mitigate but do not eliminate discovery skew.
5. **Disabled engagement metrics:** Creators can hide likes or disable comments; those rows preserve `NULL` (`pd.NA`) rather than imputing zero.
6. **Imperfect 30-day maturity for older videos:** Evergreen tech reviews continue accumulating views past 30 days, which is why the target normalizes against each creator's recent mature baseline (`usual = median of latest 10 allowed earlier posts published 7+ days earlier`).
