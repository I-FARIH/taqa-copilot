"""Import REAL dam readings from a CSV file.

Morocco's ministry publishes dam fill rates daily but offers no API,
so the bridge to real data is: download/transcribe into a CSV with
columns `dam_name,reading_date,storage_mcm,fill_rate_pct` and run

    python -m app.cli import-dams-csv path/to/file.csv

Rows land under source 'ministere-equipement-eau' and, thanks to the
(dam_id, reading_date) UPSERT, real values simply overwrite synthetic
ones for the same days. A sample file lives in data/samples/.
"""

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.ingestion.runner import get_or_create_source, ingestion_run
from app.models import Dam, DamReading

SOURCE_NAME = "ministere-equipement-eau"


def import_dam_csv(db: Session, csv_path: Path) -> int:
    source = get_or_create_source(db, SOURCE_NAME)
    dams_by_name = {d.name: d.id for d in db.scalars(select(Dam))}

    rows = []
    with open(csv_path, newline="", encoding="utf-8") as handle:
        for line_number, record in enumerate(csv.DictReader(handle), start=2):
            name = record["dam_name"].strip()
            if name not in dams_by_name:
                raise ValueError(f"line {line_number}: unknown dam '{name}' — add it to the dams table first")
            rows.append({
                "dam_id": dams_by_name[name],
                "source_id": source.id,
                "reading_date": date.fromisoformat(record["reading_date"].strip()),
                "storage_mcm": Decimal(record["storage_mcm"]),
                "fill_rate_pct": Decimal(record["fill_rate_pct"]),
            })
    if not rows:
        return 0

    statement = insert(DamReading).values(rows)
    statement = statement.on_conflict_do_update(
        index_elements=["dam_id", "reading_date"],
        set_={
            "storage_mcm": statement.excluded.storage_mcm,
            "fill_rate_pct": statement.excluded.fill_rate_pct,
            "source_id": statement.excluded.source_id,
        },
    )
    with ingestion_run(db, SOURCE_NAME) as run:
        db.execute(statement)
        db.commit()
        run.rows_upserted = len(rows)
    return len(rows)
