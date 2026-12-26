# HISAB SE — Private Deployment Bundle (`deploy/`)

This folder holds the **minimal** artifacts required to run the real FastAPI backend in a **private** deployment repository without committing raw API caches or `*.parquet` files.

> **Important:** Raw YouTube API caches (`backend/data/cache/`), secrets (`backend/.env`), and raw `*.parquet` files stay strictly excluded from git via `.gitignore`.

## Required Runtime Files for the Deployed API

| Artifact | Path in Repo | Purpose |
| --- | --- | --- |
| Minimal creators table | `deploy/creators.csv` | Static `307`-creator metadata & follower tier rate-card summary |
| Cached channel titles | `deploy/channel_titles.json` | Display-only YouTube channel titles extracted from `data/cache/youtube/channels/` (`307/307`, no API calls, no modelling change) |
| Minimal posts table (gzipped CSV) | `deploy/minimal_creator_posts.csv.gz` | Required columns only (`channel_id`, `subscriber_count`, `follower_tier`, `query_niche`, `video_id`, `published_at`, `title`, `tags`, `hashtags`, `duration_seconds`, `views`, `likes`, `comments`) for live feature extraction |
| Influencer Intel POST bundle | `backend/trained_models/influencer_intel/post_bundle.joblib` | LightGBM quantile + CQR model (publish-time mode) |
| Influencer Intel PLAN bundle | `backend/trained_models/influencer_intel/plan_bundle.joblib` | LightGBM quantile + CQR model (planning mode) |
| Trend Scout bundle | `backend/trained_models/trend_scout/trend_scout_bundle.joblib` | Frozen winning forecaster (`ridge`) |
| Trend Scout frozen taxonomy | `backend/data/topics.json` | Frozen `80` pre-final-test seen-only topics |
| Campaign Auditor bundle | `backend/trained_models/campaign_auditor/auditor_bundle.joblib` | Frozen tamper detector (`HistGradientBoostingClassifier` + `IsolationForest`) |
| Tuned planner weights | `backend/trained_models/planner/planner_params.json` | Frozen `(risk_lambda, trend_beta, trust_threshold)` selected on development dates |
| Locked unseen creator list | `backend/data/unseen_creators.json` | Fixed `31` unseen creator IDs (`seed=2027`) |

All trained bundles and frozen configs are also referenced in `backend/trained_models/` and `backend/data/` directly for local Docker Compose execution; `deploy/` contains a self-contained copy of the bundle manifest (`deploy/manifest.json`) and minimal processed tables.
