"""Audit wrapper for ingestion pipelines.

Every pipeline runs inside `ingestion_run(...)`, which writes one row
to `ingestion_runs`: when it started, when it finished, whether it
succeeded, how many rows it wrote, and the error message if it died.
That row is how you debug a bad number six months later.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import DataSource, IngestionRun


def get_or_create_source(db: Session, name: str, description: str = "") -> DataSource:
    source = db.scalar(select(DataSource).where(DataSource.name == name))
    if source is None:
        source = DataSource(name=name, description=description)
        db.add(source)
        db.commit()
    return source


@contextmanager
def ingestion_run(db: Session, source_name: str) -> Iterator[IngestionRun]:
    source = get_or_create_source(db, source_name)
    run = IngestionRun(source_id=source.id, status="running")
    db.add(run)
    db.commit()
    try:
        yield run
        run.status = "succeeded"
    except Exception as exc:
        db.rollback()  # discard whatever half-finished work errored out
        run.status = "failed"
        run.error_message = str(exc)[:2000]
        raise
    finally:
        run.finished_at = datetime.now(timezone.utc)
        db.commit()
