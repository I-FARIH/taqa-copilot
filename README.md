# ⚡ TAQA Copilot

**AI decision-intelligence platform for Morocco's energy & water sector.**
Real weather ingestion, demand forecasting that beats its baseline, and a
citation-grounded GenAI copilot — on a FastAPI + PostgreSQL backend.

> Capstone project · Python 3.12+ · FastAPI · PostgreSQL (pgvector) ·
> scikit-learn · Claude API · Docker · GitHub Actions CI

## What it does

- **Ingests real data**: 12,000+ daily weather observations for 10 Moroccan
  cities and dam sites from the Open-Meteo API, via idempotent, audited
  pipelines (every run logged in `ingestion_runs`).
- **Models the sector**: daily national electricity demand, monthly
  generation mix, and daily dam storage — generated from a documented
  physical model driven by the real weather, calibrated to Ember's real
  Morocco statistics, and honestly labeled `synthetic-demo` in the
  provenance tables. Real dam data can be imported by CSV and overwrites
  synthetic rows via the same UPSERT keys.
- **Validates itself against real data**: `python -m app.cli validate`
  compares the synthetic series month-by-month with Ember's open
  monthly electricity dataset for Morocco (39 overlapping months) —
  demand level within ~3%, seasonal shape correlation 0.90, generation-
  mix shares within a point of the real ones. See
  `docs/validation-against-real-data.md`.
- **Forecasts demand 7 days ahead**: gradient boosting on calendar,
  weather, and lag features, predicting a trend-free target (ratio to
  the trailing 7-day mean) so the trees never extrapolate — **~2.9% MAPE
  vs ~3.4% for a seasonal-naive baseline (~15% error reduction)** on a
  60-day chronological holdout, using real Open-Meteo forecast weather
  for future days. Exact figures shift slightly as new weather days are
  ingested; every trained model's metrics are versioned in the
  database. What that gap is worth in MW and dirhams:
  `docs/business-case.md`.
- **Answers questions with a GenAI copilot**: a Claude tool-use loop over
  four whitelisted read-only tools plus RAG (PostgreSQL full-text search
  over Moroccan energy/water strategy documents) — multilingual answers
  with cited sources and zero invented numbers by design.
- **Shows it all on a dashboard**: demand + forecast chart, dam fill
  meters, generation mix, and the copilot chat.

## Quickstart

```bash
# 1. Database (schema + seeds auto-apply on first start)
docker compose up -d db

# 2. Python environment
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 3. Data: ingest real weather, generate demo series, load knowledge
#    base, train models, write the 7-day forecast  (~2 min)
.venv/bin/python -m app.cli all

# 4. Run
.venv/bin/uvicorn app.main:app --reload
```

Open **http://localhost:8000** (dashboard) · **/docs** (interactive API).

Copilot chat needs an Anthropic key: `cp .env.example .env`, set
`ANTHROPIC_API_KEY`, restart. Everything else works without it.

## Architecture

```
Open-Meteo API ──► ingestion (idempotent UPSERTs + audit log)
                        │
                        ▼
                  PostgreSQL 16 ◄── synthetic generator (real-weather-driven)
                  13 tables      ◄── CSV import (real dam data)
                  + FTS + pgvector
                        │
        ┌───────────────┼──────────────────┐
        ▼               ▼                  ▼
   ML pipeline     FastAPI (REST)     RAG knowledge base
   baseline vs     /api/* endpoints   chunked docs, ts_rank
   gradient        + OpenAPI docs          │
   boosting             │                  ▼
        │               │            Claude tool-use loop
        └──► forecasts ─┤            (4 read-only tools)
                        ▼                  │
                 dashboard (charts + copilot chat)
```

## Project tour

| Path | What |
|---|---|
| `db/schema.sql` | Database source of truth — see `docs/database-design.md` |
| `app/routers/` | HTTP endpoints (thin) |
| `app/services/` | Query logic, RAG, copilot loop |
| `app/ingestion/` | Weather, synthetic generator, CSV import, audit runner |
| `app/ml/` | Feature engineering, training, recursive forecasting |
| `app/validation.py` | Synthetic series vs real Ember data — `python -m app.cli validate` |
| `app/cli.py` | `python -m app.cli all` — the whole pipeline |
| `static/index.html` | Dashboard |
| `data/documents/` | RAG knowledge base (compiled public summaries) |
| `tests/` | 19 pytest tests (unit + DB integration) |
| `docs/database-design.md` | Schema design decisions, table by table |

## Development

```bash
.venv/bin/pytest -q          # tests (integration tests auto-skip without DB)
.venv/bin/ruff check app tests
```

CI (GitHub Actions) runs lint + the full suite against a real pgvector
Postgres service container on every push.

## Data honesty

Weather is 100% real. Energy and dam series are **calibrated synthetic
demo data** — generated from the real weather by the documented model in
`app/ingestion/synthetic.py` and tagged `synthetic-demo` in
`data_sources`, so provenance is queryable. The calibration is not taken
on faith: `python -m app.cli validate` measures the gap against Ember's
real monthly Morocco data (extract in `data/samples/`, CC BY 4.0) — see
`docs/validation-against-real-data.md` for the numbers. The
knowledge-base documents are compiled summaries of public sources with
links to the originals.
