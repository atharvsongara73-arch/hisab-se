# HISAB SE — Backend (ENCODE 2027)

Modular Python backend for **HISAB SE** with three trained YouTube agents, an **OR-Tools CP-SAT** budget planner, a narrowly scoped **Gemini LLM** layer (never invents numbers), and a synchronous **FastAPI** service (SQLite default, PostgreSQL optional via `DATABASE_URL`).

> **API Contract:** See [`../docs/API_CONTRACT.md`](../docs/API_CONTRACT.md). Interactive OpenAPI docs run at `/docs`.  
> **Deployment Guide:** See [`../docs/DEPLOY.md`](../docs/DEPLOY.md) (Render & Hugging Face Spaces Docker).  
> **Report Facts & Figures:** See [`results/REPORT_FACTS.md`](results/REPORT_FACTS.md) and `results/figures/`.  
> **Declarations:** See [`../DECLARATIONS.md`](../DECLARATIONS.md) for datasets, models, libraries, and AI tools.  
> **Private Deployment Bundle:** See [`../deploy/README.md`](../deploy/README.md).

## One-Command Reproduction (Development Results Only)

From `backend/` with cached/processed data present (never runs `--final` or paid LLM calls):

```bash
python -m eval.reproduce
```

This runs, in order:
1. `python -u -m eval.run_influencer_intel --n-resamples 1000`
2. `python -u -m eval.run_trend_scout`
3. `python -u -m eval.run_campaign_auditor`
4. `python -u -m eval.run_spending_plan`

Outputs are written to `backend/results/*.json`.

## Setup & Local API Server

```bash
cd spend-it-right/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: add GEMINI_API_KEY in .env (deterministic fallback works without it)

# Seed SQLite/Postgres with the 307 real YouTube creators
python scripts/seed_youtube_creators.py

# Run API (detached if desired)
nohup uvicorn app.main:app --host 0.0.0.0 --port 8000 > /tmp/uvicorn.log 2>&1 &
sleep 2 && curl -s http://localhost:8000/api/health
```

## Docker Compose (PostgreSQL + Backend)

```bash
cd spend-it-right
docker compose up --build -d
docker compose exec backend python scripts/seed_youtube_creators.py
```

## Tests

```bash
cd spend-it-right/backend
pytest -v
```

## Key Environment Variables (`.env.example`)

- `DATABASE_URL` (default `sqlite:///./hisab_se.db`; PostgreSQL supported)
- `PLANNER_MODE` (default `real`; set `mock_stub` for stub mode)
- `GEMINI_API_KEY`, `GEMINI_MODEL` (default `gemini-3.8-flash`, Interactions API `v1`, `thinking_level="low"`, reasoning tokens billed as output)
  - `LLM_TIMEOUT_SECONDS` (default `12`), `LLM_MAX_RETRIES` (default `1`) — interactive calls fall back immediately on timeout/`5xx` (`llm_used=false`) so chat turns stay under ~15s.
  - Intro pricing through `2026-12-31`: `$0.75` / 1M input, `$3.75` / 1M output (`GEMINI_INPUT_PRICE_PER_1M`, `GEMINI_OUTPUT_PRICE_PER_1M`)
  - Standard pricing from `2027-01-01`: `$1.50` / 1M input, `$7.50` / 1M output (`GEMINI_STD_INPUT_PRICE_PER_1M`, `GEMINI_STD_OUTPUT_PRICE_PER_1M`)
- `CORS_ORIGINS` (default `http://localhost:3000,http://localhost:5173`)
- `FIXED_BUDGET_INR`, `MIN_CREATORS`, `MAX_MEGA_CREATORS`, `MAX_POSTS_PER_CREATOR`, `MAX_BUDGET_SHARE_PER_CREATOR`

## Planner Parameter Selection Rule (Development Data Only)

Because 8 development scenarios are too few to distinguish tiny differences in realized views, and the problem statement requires uncertainty to affect choices and every agent to be able to change the plan: among all `(risk_lambda, trend_beta, trust_threshold)` grid points whose total dev views are within **2%** of the best grid point (`>= 0.98 * max_dev_views`), select the one with the **highest `risk_lambda`**, then **highest `trend_beta`**, then **lowest `trust_threshold`**. Frozen values live in `backend/trained_models/planner/planner_params.json`.
