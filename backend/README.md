# HISAB SE — Backend (ENCODE 2027)

Modular FastAPI backend for **HISAB SE**, coordinating three analytical/ML agents and a Google OR-Tools CP-SAT budget optimizer under the fixed ₹10,00,000 challenge constraints.

> **Frontend Integration:** See [`../docs/API_CONTRACT.md`](../docs/API_CONTRACT.md) for exact request/response schemas, example JSON payloads, status codes, and error formats. Interactive OpenAPI docs run at `/docs` and `/redoc`.

## Architecture Overview

- **Trend Scout Agent** (`app/agents/trend_scout.py`): Weekly historical topic aggregation and 4-week damped lagged-Ridge forecasting with confidence intervals.
- **Influencer Intel Agent** (`app/agents/influencer_intel.py` + `app/ml/`): Trains **XGBoost** (mean + `q=0.10/0.90` quantiles) benchmarked against a **Ridge** baseline on strict **chronological 8/2/2-month splits** with zero-leakage `shift(1)` point-in-time features and **split conformal interval calibration**.
- **Campaign Auditor Agent** (`app/agents/campaign_auditor.py` + `app/ml/anomaly_model.py`): Hybrid `IsolationForest` + peer-normalized statistical anomaly detector and TF-IDF cosine-similarity brief relevance scorer.
- **Central Orchestrator** (`app/orchestrator/`): Coordinates Trend Scout → parallel Influencer Intel & Campaign Auditor → strict validation, missing-output fallbacks, conflict resolution → optimizer handoff.
- **Budget Optimizer** (`app/optimizer/`): **Google OR-Tools CP-SAT** exact integer solver enforcing:
  - Fixed budget `₹10,00,000`
  - At least `4` creators
  - At most `2` creators with `1M+` followers
  - At most `3` posts per creator
  - At most `35%` (`₹3,50,000`) of total budget per creator
  - Exact follower-tier INR rate card (`₹5k / ₹12k / ₹40k / ₹1.2L / ₹3L`)

## Data Provenance

Bundled data is **100% synthetic demo data** (`360` creators, `17,932` posts across `12` months), explicitly labeled `is_synthetic=true` and `data_source="synthetic_demo"`. See [`data/DATA_DOCUMENTATION.md`](./data/DATA_DOCUMENTATION.md) for details, missing-value handling, real CSV ingestion, and limitations.

## Quickstart (Docker Compose — PostgreSQL + Backend)

```bash
cd spend-it-right
docker compose up --build -d
```

Seed the PostgreSQL database and run training if desired:

```bash
docker compose exec backend python scripts/seed_db.py
docker compose exec backend python scripts/train_models.py --version xgb-v1-demo
```

Open `http://localhost:8000/docs` or check `http://localhost:8000/api/health`.

## Local Development (without Docker)

```bash
cd spend-it-right/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

# 1. Generate synthetic dataset (already pre-generated in data/processed/)
python scripts/generate_synthetic_data.py

# 2. Train ML models on chronological splits
python scripts/train_models.py --version xgb-v1-demo

# 3. Apply Alembic migrations & seed DB (configure DATABASE_URL in .env)
alembic upgrade head
python scripts/seed_db.py

# 4. Run API server
uvicorn app.main:app --reload --port 8000
```

## Running Automated Tests

```bash
cd spend-it-right/backend
pytest
```

## Environment Variables

See [`.env.example`](./.env.example) for all configuration keys (`DATABASE_URL`, `CORS_ORIGINS`, `FIXED_BUDGET_INR`, `MODEL_DIR`, `ACTIVE_MODEL_VERSION`, auditor thresholds, and solver settings).
