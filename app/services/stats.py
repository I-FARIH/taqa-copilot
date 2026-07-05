"""Read-side query helpers shared by the REST endpoints and the copilot.

Endpoints stay thin; anything that involves a real query lives here so
the copilot's tools can reuse the exact same logic (one source of
truth for every number the platform reports).
"""

from datetime import date, timedelta

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    Dam,
    DamReading,
    EnergyMetric,
    EnergyReading,
    Location,
    Region,
    WeatherObservation,
)


def dam_status(db: Session) -> list[dict]:
    """Latest reading per dam (DISTINCT ON = 'first row per group')."""
    latest = (
        select(DamReading)
        .distinct(DamReading.dam_id)
        .order_by(DamReading.dam_id, DamReading.reading_date.desc())
        .subquery()
    )
    rows = db.execute(
        select(Dam, latest.c.reading_date, latest.c.storage_mcm, latest.c.fill_rate_pct)
        .outerjoin(latest, latest.c.dam_id == Dam.id)
        .order_by(Dam.capacity_mcm.desc())
    ).all()
    return [
        {
            "dam_id": dam.id,
            "name": dam.name,
            "basin": dam.basin,
            "capacity_mcm": float(dam.capacity_mcm),
            "reading_date": reading_date,
            "storage_mcm": float(storage) if storage is not None else None,
            "fill_rate_pct": float(fill) if fill is not None else None,
        }
        for dam, reading_date, storage, fill in rows
    ]


def dam_history(db: Session, dam_id: int, days: int = 365) -> list[dict]:
    # Anchor the window on the latest reading, not on today: ingested
    # data lags real time, and "last 30 days" should mean the last 30
    # days OF DATA, not an empty window.
    latest = db.scalar(
        select(func.max(DamReading.reading_date)).where(DamReading.dam_id == dam_id)
    )
    if latest is None:
        return []
    since = latest - timedelta(days=days)
    rows = db.execute(
        select(DamReading.reading_date, DamReading.storage_mcm, DamReading.fill_rate_pct)
        .where(DamReading.dam_id == dam_id, DamReading.reading_date >= since)
        .order_by(DamReading.reading_date)
    ).all()
    return [
        {"reading_date": d, "storage_mcm": float(s), "fill_rate_pct": float(f)}
        for d, s, f in rows
    ]


def energy_series(
    db: Session,
    metric_code: str,
    granularity: str = "daily",
    days: int = 365,
    region_id: int | None = None,
) -> dict | None:
    metric = db.scalar(select(EnergyMetric).where(EnergyMetric.code == metric_code))
    if metric is None:
        return None
    # Anchor on the latest data point (see dam_history for why)
    latest = db.scalar(
        select(func.max(EnergyReading.period_start)).where(
            EnergyReading.metric_id == metric.id,
            EnergyReading.granularity == granularity,
        )
    )
    since = (latest or date.today()) - timedelta(days=days)
    query = (
        select(EnergyReading.period_start, EnergyReading.value)
        .where(
            EnergyReading.metric_id == metric.id,
            EnergyReading.granularity == granularity,
            EnergyReading.period_start >= since,
        )
        .order_by(EnergyReading.period_start)
    )
    query = query.where(
        EnergyReading.region_id == region_id if region_id is not None
        else EnergyReading.region_id.is_(None)
    )
    scope = "national"
    if region_id is not None:
        scope = db.scalar(select(Region.name).where(Region.id == region_id)) or "unknown"
    return {
        "metric": metric.code,
        "unit": metric.unit,
        "granularity": granularity,
        "scope": scope,
        "points": [{"period_start": d, "value": float(v)} for d, v in db.execute(query)],
    }


def latest_weather(db: Session, location_name: str | None = None) -> list[dict]:
    latest = (
        select(WeatherObservation)
        .distinct(WeatherObservation.location_id)
        .order_by(WeatherObservation.location_id, WeatherObservation.observed_on.desc())
        .subquery()
    )
    query = (
        select(Location.name, latest)
        .join(latest, latest.c.location_id == Location.id)
        .order_by(Location.name)
    )
    if location_name:
        query = query.where(Location.name.ilike(location_name))
    return [
        {
            "location": row.name,
            "observed_on": row.observed_on,
            "temp_min_c": float(row.temp_min_c) if row.temp_min_c is not None else None,
            "temp_max_c": float(row.temp_max_c) if row.temp_max_c is not None else None,
            "precipitation_mm": float(row.precipitation_mm) if row.precipitation_mm is not None else None,
            "wind_speed_max_kmh": float(row.wind_speed_max_kmh) if row.wind_speed_max_kmh is not None else None,
        }
        for row in db.execute(query)
    ]
