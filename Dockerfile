# Slim CPU-only container built from the repo root using the deploy/ bundle.
# Needs NO parquet files and NO raw API cache. Auto-creates and seeds SQLite on first start.

FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY backend/requirements-runtime.txt .
RUN pip wheel --wheel-dir /wheels --prefer-binary -r requirements-runtime.txt

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    PLANNER_MODE=real \
    DATABASE_URL=sqlite:////srv/backend/hisab_se.db \
    AUTO_CREATE_TABLES=true \
    LLM_TIMEOUT_SECONDS=12 \
    LLM_MAX_RETRIES=1 \
    CORS_ORIGINS=http://localhost:5173

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 --shell /bin/bash appuser

WORKDIR /srv/backend

COPY --from=builder /wheels /wheels
COPY backend/requirements-runtime.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements-runtime.txt \
    && rm -rf /wheels

# Copy only runtime backend modules, trained model bundles, frozen metadata, and deploy/ bundle
COPY --chown=appuser:appuser backend/app ./app
COPY --chown=appuser:appuser backend/planner ./planner
COPY --chown=appuser:appuser backend/ml ./ml
COPY --chown=appuser:appuser backend/services ./services
COPY --chown=appuser:appuser backend/eval/__init__.py ./eval/__init__.py
COPY --chown=appuser:appuser backend/eval/targets.py ./eval/targets.py
COPY --chown=appuser:appuser backend/scripts/seed_youtube_creators.py ./scripts/seed_youtube_creators.py
COPY --chown=appuser:appuser backend/alembic ./alembic
COPY --chown=appuser:appuser backend/alembic.ini ./alembic.ini
COPY --chown=appuser:appuser backend/data/topics.json ./data/topics.json
COPY --chown=appuser:appuser backend/data/unseen_creators.json ./data/unseen_creators.json
COPY --chown=appuser:appuser backend/trained_models/influencer_intel ./trained_models/influencer_intel
COPY --chown=appuser:appuser backend/trained_models/trend_scout ./trained_models/trend_scout
COPY --chown=appuser:appuser backend/trained_models/campaign_auditor ./trained_models/campaign_auditor
COPY --chown=appuser:appuser backend/trained_models/planner ./trained_models/planner
COPY --chown=appuser:appuser deploy /srv/deploy

RUN mkdir -p /srv/backend/data/cache/llm /srv/backend/data/sqlite && chown -R appuser:appuser /srv/backend /srv/deploy

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD sh -c 'curl -fsS http://127.0.0.1:${PORT:-8000}/api/health || exit 1'

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
