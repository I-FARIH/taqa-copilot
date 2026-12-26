# ⚡ TAQA Copilot

**AI decision-intelligence platform for Morocco's energy & water sector.**
Real weather ingestion, demand forecasting measured against a baseline, and a
citation-grounded GenAI copilot — on a FastAPI + PostgreSQL backend.

> Capstone project · Python 3.12+ · FastAPI · PostgreSQL (pgvector) ·
> scikit-learn · Gemini / Claude API · Docker · GitHub Actions CI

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
  the trailing 7-day mean) so the trees never extrapolate. **One day
  ahead, it scores 2.87% MAPE vs 3.44% for a seasonal-naive baseline
  (16.6% error reduction)** on a 60-day chronological holdout. Future
  days use real Open-Meteo forecast weather. **Known limitation:** that
  score is not the 7-day accuracy. The 7-day forecast is recursive, so
  errors accumulate: replayed over the same holdout, it averages about
  4.0% MAPE vs 3.5% for the baseline, and beats it only 1–2 days ahead.
  Next step: a direct model per horizon. *Figures as of the run of 2026-08-14
  (`model_versions` id 23).* They shift as new weather days are
  ingested — the holdout window moves with them — so every trained
  model's metrics are versioned in the database rather than fixed
  here. Quote the pair and its run date, never a lone number. What that
  gap is worth in MW and dirhams: `docs/business-case.md`.
- **Answers questions with a GenAI copilot**: an LLM tool-use loop over
  four whitelisted read-only tools plus RAG (PostgreSQL full-text search
  over Moroccan energy/water strategy documents) — multilingual answers
  with cited sources and zero invented numbers by design. Runs on either
  **Gemini** (default, free tier) or **Claude**, selected by
  `LLM_PROVIDER`; the tool schemas and grounding rules are shared, so the
  provider is plumbing rather than behaviour.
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

### Copilot API key

Everything except the copilot chat works with no key at all — the chat
endpoint returns a short message telling you what to set instead of
erroring.

To enable it, `cp .env.example .env` and set **one** provider:

| Provider | `LLM_PROVIDER` | Key variable | Where to get it |
|---|---|---|---|
| Gemini *(default, free tier)* | `gemini` | `GEMINI_API_KEY` | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| Claude | `claude` | `ANTHROPIC_API_KEY` | [console.anthropic.com](https://console.anthropic.com) |

Then restart. Both drive the identical tool-use loop over the same four
tools and the same grounding rules; only the message format differs.

**Gemini free-tier realities**, both handled in `app/services/copilot.py`:

- **Quotas are per model, per day, and small.** `gemini-3.7-flash` allows
  20 requests/day, and one copilot question costs two or more calls
  (decide-tool, then answer) — so roughly 10 questions and you're out.
  Because the limit is per *model* rather than per key, a `429` doesn't
  mean you're finished: the loop fails over to the next entry in
  `GEMINI_FALLBACK_MODELS`.
- **Models get retired, and it surfaces at call time** as a `404`, not at
  startup — so it would appear mid-demo. Handled by the same failover.
- **Transient `503 high demand`** is separate: that's capacity, not quota,
  so the loop retries the *same* model with backoff before moving on.

Set `LLM_PROVIDER=claude` and it uses Claude instead, where none of this
applies — you're paying, so there's no free-tier quota to run out of.

**Before any live demo, run the preflight:**

```bash
python -m app.cli check-llm
```

It probes every model in the chain and reports which are usable, so you
find out about an exhausted quota at your desk rather than in front of an
audience. Exits non-zero if nothing is usable, so it can gate a script.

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
        │               │            LLM tool-use loop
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
| `app/cli.py` | `python -m app.cli all` — the whole pipeline; `check-llm` — pre-demo preflight |
| `static/index.html` | Dashboard |
| `data/documents/` | RAG knowledge base (compiled public summaries) |
| `tests/` | pytest suite: unit · DB integration · live-LLM (each tier auto-skips if its dependency is missing) |
| `docs/database-design.md` | Schema design decisions, table by table |

## Development

```bash
.venv/bin/pytest -q          # unit tests always run; DB and live-LLM
                             # tiers skip unless their deps are present
.venv/bin/ruff check app tests
.venv/bin/python -m app.cli check-llm   # pre-demo: is the copilot usable?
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
