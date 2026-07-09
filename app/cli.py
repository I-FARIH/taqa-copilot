"""Command-line pipeline runner.

    python -m app.cli ingest-weather        # real Open-Meteo data → DB
    python -m app.cli generate-synthetic    # calibrated demo energy + dam data
    python -m app.cli import-dams-csv FILE  # real dam readings from CSV
    python -m app.cli ingest-docs           # (re)load knowledge base for RAG
    python -m app.cli train-forecast        # train models + 7-day forecast
    python -m app.cli validate              # synthetic series vs real Ember data
    python -m app.cli all                   # everything above, in order

Idempotent by design: every step UPSERTs, so re-running is safe.
"""

import argparse
import sys
from pathlib import Path

from app.database import SessionLocal

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"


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
    args = parser.parse_args()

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
