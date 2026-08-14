"""Command-line pipeline runner.

    python -m app.cli ingest-weather        # real Open-Meteo data → DB
    python -m app.cli generate-synthetic    # calibrated demo energy + dam data
    python -m app.cli import-dams-csv FILE  # real dam readings from CSV
    python -m app.cli ingest-docs           # (re)load knowledge base for RAG
    python -m app.cli train-forecast        # train models + 7-day forecast
    python -m app.cli validate              # synthetic series vs real Ember data
    python -m app.cli all                   # everything above, in order
    python -m app.cli check-llm             # PRE-DEMO: is the copilot usable?

Idempotent by design: every step UPSERTs, so re-running is safe.
"""

import argparse
import sys
from pathlib import Path

from app.database import SessionLocal

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"


def check_llm() -> int:
    """Pre-demo preflight: can the copilot actually answer right now?

    Free-tier quotas are per model per day and small, and a retired model
    fails at call time — both of which would otherwise surface in front of
    an audience. This probes each model in the chain with one tiny request
    and reports which are usable. Returns a shell exit code so it can gate
    a script: 0 = at least one model works, 1 = none do.
    """
    from app.config import get_settings

    settings = get_settings()

    if settings.llm_provider == "claude":
        if not settings.anthropic_api_key:
            print("✗ LLM_PROVIDER=claude but ANTHROPIC_API_KEY is empty")
            return 1
        print(f"provider: claude · model: {settings.anthropic_model}")
        print("  (no quota probe implemented for Claude — it is paid, so there is")
        print("   no free-tier daily cap to run out of)")
        return 0

    if not settings.gemini_api_key:
        print("✗ LLM_PROVIDER=gemini but GEMINI_API_KEY is empty")
        print("  Get a key at https://aistudio.google.com/apikey")
        return 1

    from google import genai
    from google.genai import errors

    client = genai.Client(api_key=settings.gemini_api_key)
    chain = settings.gemini_model_chain
    print(f"provider: gemini · {len(chain)} model(s) in the chain\n")

    usable = 0
    for model in chain:
        try:
            client.models.generate_content(model=model, contents="ok")
            print(f"  ✓ {model:28} available")
            usable += 1
        except errors.APIError as exc:
            code = getattr(exc, "code", None)
            reason = {
                429: "QUOTA EXHAUSTED for today",
                404: "not available to this key (retired?)",
                503: "temporarily overloaded",
            }.get(code, f"error {code}")
            print(f"  ✗ {model:28} {reason}")
        except Exception as exc:  # noqa: BLE001
            print(f"  ✗ {model:28} {type(exc).__name__}")

    print()
    if usable == 0:
        print("NO USABLE MODEL — the copilot cannot answer right now.")
        print("Free-tier quotas reset daily; add another model to")
        print("GEMINI_FALLBACK_MODELS, or switch LLM_PROVIDER=claude.")
        return 1

    print(f"{usable}/{len(chain)} models usable — the copilot will answer.")
    if usable < len(chain):
        print("Some of your fallbacks are already spent; a long demo could")
        print("exhaust the rest. One question costs 2+ requests.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest-weather")
    sub.add_parser("generate-synthetic")
    csv_parser = sub.add_parser("import-dams-csv")
    csv_parser.add_argument("csv_path", type=Path)
    sub.add_parser("ingest-docs")
    sub.add_parser("train-forecast")
    sub.add_parser("validate")
    sub.add_parser("all")
    sub.add_parser("check-llm")
    args = parser.parse_args()

    if args.command == "check-llm":
        sys.exit(check_llm())

    db = SessionLocal()
    try:
        if args.command in ("ingest-weather", "all"):
            from app.ingestion.weather import ingest_weather
            print("Ingesting weather from Open-Meteo (real data)...")
            print(f"  upserted {ingest_weather(db)} observations")

        if args.command in ("generate-synthetic", "all"):
            from app.ingestion.synthetic import (
                generate_dam_readings,
                generate_energy_demand,
                generate_generation_mix,
            )
            print("Generating calibrated synthetic series (source='synthetic-demo')...")
            print(f"  demand rows: {generate_energy_demand(db)}")
            print(f"  generation-mix rows: {generate_generation_mix(db)}")
            print(f"  dam readings: {generate_dam_readings(db)}")

        if args.command == "import-dams-csv":
            from app.ingestion.dams_csv import import_dam_csv
            print(f"  imported {import_dam_csv(db, args.csv_path)} real dam readings")

        if args.command in ("ingest-docs", "all"):
            from app.services.rag import ingest_documents
            print("Loading knowledge base documents...")
            print(f"  documents ingested: {ingest_documents(db, DOCS_DIR)}")

        if args.command in ("train-forecast", "all"):
            from app.ml.train import forecast_demand, train_and_evaluate
            print("Training + evaluating on held-out 60 days...")
            results = train_and_evaluate(db)
            print(f"  baseline (seasonal naive): MAPE {results['baseline']['mape_pct']}%")
            print(f"  gradient boosting:         MAPE {results['gbm']['mape_pct']}%  "
                  f"({results['gbm']['improvement_vs_baseline_pct']}% better)")
            print("Forecasting next 7 days (real Open-Meteo forecast weather)...")
            forecast = forecast_demand(db)
            for point in forecast["points"]:
                print(f"  {point['horizon_date']}: {point['predicted_value']} GWh")

        if args.command in ("validate", "all"):
            from app.validation import print_report, validate_against_ember
            print("Validating synthetic series against Ember (real, CC BY 4.0)...")
            print_report(validate_against_ember(db))
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
