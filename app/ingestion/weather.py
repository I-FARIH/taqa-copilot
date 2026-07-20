"""Real weather ingestion from the Open-Meteo APIs (free, no API key).

Two endpoints are involved:
  * archive-api.open-meteo.com — historical daily data (lags ~5 days
    behind real time)
  * api.open-meteo.com/v1/forecast — recent past + future days; the
    ML pipeline calls `fetch_forecast_daily` at prediction time.

We ingest every location (cities AND dam sites — dam inflow modelling
needs rain where the dam is, not where people live) and UPSERT on the
(location_id, observed_on) unique key, so re-running is always safe.
"""

import time
from datetime import date, timedelta
from decimal import Decimal

import httpx
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.ingestion.runner import get_or_create_source, ingestion_run
from app.models import Location, WeatherObservation

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DAILY_VARS = "temperature_2m_min,temperature_2m_max,precipitation_sum,wind_speed_10m_max"
HISTORY_START = date(2023, 1, 1)
ARCHIVE_LAG_DAYS = 6  # the archive API trails real time by ~5 days


def _get(url: str, params: dict) -> dict:
    """GET with three retries — public APIs hiccup, pipelines shouldn't."""
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = httpx.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Open-Meteo request failed after 3 attempts: {last_error}")


def fetch_archive_daily(lat: float, lon: float, start: date, end: date) -> dict:
    return _get(ARCHIVE_URL, {
        "latitude": lat, "longitude": lon,
        "start_date": start.isoformat(), "end_date": end.isoformat(),
        "daily": DAILY_VARS, "timezone": "UTC",
    })


def fetch_forecast_daily(lat: float, lon: float, days: int = 7, past_days: int = 0) -> dict:
    """`past_days` pulls recent-past weather alongside the forecast —
    used to backfill the gap between the archive's lag and today."""
    return _get(FORECAST_URL, {
        "latitude": lat, "longitude": lon,
        "daily": DAILY_VARS, "forecast_days": days, "past_days": past_days,
        "timezone": "UTC",
    })


def _to_decimal(value: float | None) -> Decimal | None:
    return None if value is None else Decimal(str(round(value, 1)))


def ingest_weather(db: Session, start: date | None = None) -> int:
    """Pull daily weather for every location into weather_observations.

    Incremental by design: each location resumes the day after its
    latest stored observation, so daily cron runs stay cheap.
    Returns the number of rows upserted.
    """
    end = date.today() - timedelta(days=ARCHIVE_LAG_DAYS)
    source = get_or_create_source(db, "open-meteo")
    total = 0

    with ingestion_run(db, "open-meteo") as run:
        for loc in db.scalars(select(Location).order_by(Location.id)):
            latest = db.scalar(
                select(func.max(WeatherObservation.observed_on))
                .where(WeatherObservation.location_id == loc.id)
            )
            loc_start = start or (latest + timedelta(days=1) if latest else HISTORY_START)
            if loc_start > end:
                continue  # already up to date

            payload = fetch_archive_daily(float(loc.latitude), float(loc.longitude), loc_start, end)
            daily = payload["daily"]
            rows = [
                {
                    "location_id": loc.id,
                    "source_id": source.id,
                    "observed_on": date.fromisoformat(day),
                    "temp_min_c": _to_decimal(daily["temperature_2m_min"][i]),
                    "temp_max_c": _to_decimal(daily["temperature_2m_max"][i]),
                    "precipitation_mm": _to_decimal(daily["precipitation_sum"][i]),
                    "wind_speed_max_kmh": _to_decimal(daily["wind_speed_10m_max"][i]),
                }
                for i, day in enumerate(daily["time"])
                # skip days the archive hasn't filled in yet (all-null tail)
                if daily["temperature_2m_max"][i] is not None
            ]
            if not rows:
                continue

            statement = insert(WeatherObservation).values(rows)
            statement = statement.on_conflict_do_update(
                index_elements=["location_id", "observed_on"],
                set_={
                    col: statement.excluded[col]
                    for col in ("temp_min_c", "temp_max_c", "precipitation_mm",
                                "wind_speed_max_kmh", "source_id")
                },
            )
            db.execute(statement)
            db.commit()
            # rowcount is unreliable for multi-row UPSERTs on psycopg,
            # so count what we sent rather than what the driver reports
            total += len(rows)
            time.sleep(0.3)  # be polite to the free API

        run.rows_upserted = total
    return total
