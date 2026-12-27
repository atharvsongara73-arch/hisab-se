# HISAB SE — Creator Campaign Backend (ENCODE 2027)

Modular Python backend for **HISAB SE**: three trained real-data YouTube agents (**Influencer Intel**, **Trend Scout**, **Campaign Auditor**), a constraint-enforcing **OR-Tools CP-SAT** budget planner, a narrowly scoped **Gemini LLM** layer (never invents numbers, falls back deterministically within ~15s), and a synchronous **FastAPI** API (SQLite default, PostgreSQL optional).

## Key Docs & Artifacts
- **Deployment Guide (Render & Hugging Face Spaces):** [`docs/DEPLOY.md`](docs/DEPLOY.md)
- **Frontend API Contract:** [`docs/API_CONTRACT.md`](docs/API_CONTRACT.md) (live Swagger at `/docs`)
- **Report Facts & Figures:** [`backend/results/REPORT_FACTS.md`](backend/results/REPORT_FACTS.md) and `backend/results/figures/`
- **Declarations (Models, Libraries, Datasets, AI Tools):** [`DECLARATIONS.md`](DECLARATIONS.md)
- **Data Provenance & Locked Splits:** [`backend/data/DATA_NOTE.md`](backend/data/DATA_NOTE.md)
- **Private Deployment Bundle:** [`deploy/README.md`](deploy/README.md)

## Quick Setup (Local Dev)

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Optional: set GEMINI_API_KEY in .env (deterministic fallback runs without it)

# Auto-creates SQLite and seeds the 307 YouTube creators on first start:
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Reproduce Final Headline Metrics from Saved Predictions

No YouTube API key, `.parquet` file, or ML bundles are needed to verify the final headline metrics from the committed prediction CSVs:

```bash
python backend/results/tools/reproduce_from_saved.py
```

*(Note: `backend/results/tools/reproduce_from_saved.py` is a post-freeze verification helper and is **not** part of the frozen code. Running the full end-to-end training/evaluation pipeline requires re-downloading the YouTube data with `backend/data/collect_youtube.py`; a new collection will differ because public view counts change over time. Saved predictions are provided because of YouTube Data API terms, which disallow redistributing raw collected datasets.)*

## One-Command Development Reproduction

From `backend/` (with cached/processed data present; never runs `--final` or paid LLM calls):

```bash
python -m eval.reproduce
```

Runs `eval.run_influencer_intel`, `eval.run_trend_scout`, `eval.run_campaign_auditor`, and `eval.run_spending_plan` on development splits only and saves reports under `backend/results/`.

To regenerate `backend/results/REPORT_FACTS.md` and the 4 PNG charts under `backend/results/figures/` (development/flat schema):

```bash
python -m eval.make_report_assets
```

## Docker

```bash
docker compose up --build
```

See [`docs/DEPLOY.md`](docs/DEPLOY.md) for Render and Hugging Face Spaces instructions, env vars, and measured memory/cold-start metrics.

## Tests

```bash
cd backend
pytest -v
```
