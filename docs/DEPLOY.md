# Deploying HISAB SE Backend

The repository-root [`Dockerfile`](../Dockerfile) builds a self-contained **CPU-only** image using **only** the `deploy/` bundle (`creators.csv`, `channel_titles.json`, `minimal_creator_posts.csv.gz`), frozen `trained_models/`, and `backend/data/{topics.json,unseen_creators.json}`. No `.parquet` files, no raw API cache, and no manual seeding steps are required: on first start the app listens on `$PORT` (default `8000`), creates the SQLite database if missing, seeds the `307` YouTube creators (`3,070` recent post rows), and serves `/api/health`.

> **Important:** Build from the **repository root** using [`Dockerfile`](../Dockerfile) (not `backend/Dockerfile`, which cannot see `deploy/`). Because `deploy/` and `trained_models/` are for a **private repo**, deploy from your private GitHub repository or Space.

---

## Measured Runtime Footprint (Clean Checkout Verification)

Measured from an isolated temp checkout containing **zero** `.parquet`, `.db`, `.env`, or cache files:

| Metric | Measured Value | Notes |
| --- | --- | --- |
| Cold-start time (to `/api/health` 200) | `13.1 s` (`13,082 ms`) | Includes SQLite table creation + auto-seeding `307` creators & `3,070` posts |
| Peak memory (`VmHWM` / `VmRSS`) | `410 MiB` (`419,632 kB` / `419,524 kB`) | Recommend **1 GB RAM+** for comfortable headroom (`512 MB` Starter is tight under concurrent requests) |
| First cold `/plan` latency | `37.8 s` (`37,846 ms`) | Loads LightGBM, Trend Scout, Auditor bundles + computes full ablations & perturbations |
| Docker image size (`hisab-se:freeze`) | `1.32 GB` (`1,316,497,924` B) | CPU-only `python:3.12-slim` using `backend/requirements-runtime.txt` (excludes `xgboost`, `pyarrow`, `pytest`, `matplotlib`) |

---

## Environment Variables

| Variable | Required | Default | Description |
| --- | :---: | --- | --- |
| `GEMINI_API_KEY` | No | *(empty)* | Google Gemini API key for brief parsing, disagreement settlement, and `/chat` narration. If omitted, the API uses deterministic fallback (`llm_used=false`). **Never commit this key.** |
| `CORS_ORIGINS` | Yes (prod) | `http://localhost:5173` | Comma-separated list of allowed frontend origins (e.g., `https://your-app.vercel.app,http://localhost:5173`). |
| `PLANNER_MODE` | No | `real` | `real` (trained ML agents + OR-Tools CP-SAT) or `mock_stub` (integration stub). |
| `DATABASE_URL` | No | `sqlite:////srv/backend/hisab_se.db` | Optional PostgreSQL URL (e.g., `postgresql+psycopg://user:pass@host:5432/db`). SQLite is auto-created and auto-seeded when missing. |
| `LLM_TIMEOUT_SECONDS` | No | `12` | Per-call interactive timeout for Gemini. On timeout or `5xx`, the app falls back immediately (`llm_used=false`) so chat turns stay under ~15s. |
| `LLM_MAX_RETRIES` | No | `1` | Retries on non-timeout/non-`5xx` transient errors (e.g., `429`). |
| `PORT` | No | `8000` | Port bound by `uvicorn` (auto-injected by Render; set `7860` on Hugging Face Spaces). |
| `GEMINI_MODEL` | No | `gemini-3.8-flash` | Gemini model ID on the Interactions API `v1`. |

Optional configurable planning limits: `FIXED_BUDGET_INR` (`1000000`), `MIN_CREATORS` (`4`), `MAX_MEGA_CREATORS` (`2`), `MAX_POSTS_PER_CREATOR` (`3`), `MAX_BUDGET_SHARE_PER_CREATOR` (`0.35`).

---

## Option 1: Render (Docker Web Service)

1. Push your **private** repo (including `Dockerfile`, `deploy/`, `backend/trained_models/`, and `backend/data/{topics.json,unseen_creators.json}`) to GitHub.
2. In Render Dashboard: **New + → Web Service → Connect repository**.
3. Configure:
   - **Runtime:** `Docker`
   - **Root Directory:** *(leave blank — repo root)*
   - **Dockerfile Path:** `./Dockerfile`
   - **Health Check Path:** `/api/health`
   - **Instance Type:** `Standard` (`2 GB`) recommended (minimum `Starter` `512 MB` is tight relative to the `410 MiB` peak RSS).
4. Set **Environment Variables** in Render:
   - `GEMINI_API_KEY` *(secret)*
   - `CORS_ORIGINS` = `https://<your-frontend-domain>,http://localhost:5173`
   - `PLANNER_MODE` = `real`
   - `LLM_TIMEOUT_SECONDS` = `12`
   - `LLM_MAX_RETRIES` = `1`
   - Optional: `DATABASE_URL` = your Render PostgreSQL URL (note: if using Postgres, run `alembic upgrade head && python scripts/seed_youtube_creators.py` once after provisioning).
5. Deploy. Render injects `PORT` automatically and verifies `/api/health`.

---

## Option 2: Hugging Face Spaces (Docker)

1. Create a new **private** Space on Hugging Face:
   - **SDK:** `Docker` (blank template)
   - **Hardware:** `CPU Basic` (`2 vCPU, 16 GB RAM` — plenty of headroom above `410 MiB` RSS).
2. Add the Space remote and push this repo (or mirror the private GitHub repo). Ensure the Space's `README.md` YAML frontmatter includes:
   ```yaml
   title: HISAB SE API
   sdk: docker
   app_port: 7860
   ```
3. In **Settings → Variables and secrets**:
   - **Secret:** `GEMINI_API_KEY`
   - **Variable:** `PORT` = `7860`
   - **Variable:** `PLANNER_MODE` = `real`
   - **Variable:** `CORS_ORIGINS` = `https://<your-frontend-domain>,http://localhost:5173`
   - **Variable:** `LLM_TIMEOUT_SECONDS` = `12`
   - **Variable:** `LLM_MAX_RETRIES` = `1`
   - Optional **Secret:** `DATABASE_URL` (PostgreSQL URL for persistent multi-restart storage).
4. Wait for the Docker build and confirm `GET https://<space>.hf.space/api/health` returns `"status": "ok"` and `"creators_count": 307`.

---

## Local Docker Compose

```bash
# Default SQLite mode (persists DB in named volume hisab_se_sqlite)
docker compose up --build

# Optional PostgreSQL profile
docker compose --profile postgres up --build
```
