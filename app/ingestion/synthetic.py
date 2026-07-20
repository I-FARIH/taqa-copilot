"""Synthetic-but-calibrated demo data for energy demand and dam levels.

WHY SYNTHETIC, AND WHY THAT'S HONEST
------------------------------------
Morocco publishes dam fill rates and energy statistics, but not
through machine-readable APIs. Rather than scrape fragile websites or
fake provenance, this module *generates* those series from a simple
physical/behavioural model driven by the REAL weather we ingested,
calibrated to real public anchor figures (Ember's open monthly data
puts Morocco's 2023 demand at ~40.6 TWh ≈ 111 GWh/day, growing
~5–6 %/yr through 2025; Al Massira sat near historic lows in 2023–24).
`python -m app.cli validate` measures the remaining gap to the real
series — see app/validation.py.

Every generated row carries source = 'synthetic-demo', so nothing in
the database ever pretends to be real. Real dam data can be imported
any time via the CSV path (app/ingestion/dams_csv.py) and will simply
sit alongside under its own source id.

Because demand is generated FROM real temperature, the Phase 2 model
has a genuine weather→demand relationship to learn — the whole ML
pipeline stays meaningful.

Everything is deterministic (fixed random seed): re-running produces
identical data, and the UPSERTs make re-running safe.
"""

import math
import random
from datetime import date
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.ingestion.runner import get_or_create_source, ingestion_run
from app.models import (
    Dam,
    DamReading,
    EnergyMetric,
    EnergyReading,
    Location,
    WeatherObservation,
)

SOURCE_NAME = "synthetic-demo"
SOURCE_DESCRIPTION = (
    "Generated demo data, calibrated to public figures and driven by real "
    "ingested weather. NOT real measurements — see app/ingestion/synthetic.py."
)

BASE_DEMAND_GWH = 110.0        # Ember 2023: ~40.6 TWh / 365 days, less weather uplift
ANNUAL_GROWTH = 0.055          # Ember 2023→2025: +5.3 %, +6.6 %
WEEKDAY_FACTORS = [1.02, 1.03, 1.03, 1.02, 1.00, 0.95, 0.92]  # Mon..Sun

# Starting fill rates reflect the real 2023 drought situation.
DAM_START_FILL = {"Al Massira": 0.06, "Bin El Ouidane": 0.13, "Oued El Makhazine": 0.52}


def _national_daily_weather(db: Session) -> list[tuple[date, float, float]]:
    """(day, avg tmax, avg tmin) across city locations, oldest first."""
    rows = db.execute(
        select(
            WeatherObservation.observed_on,
            func.avg(WeatherObservation.temp_max_c),
            func.avg(WeatherObservation.temp_min_c),
        )
        .join(Location)
        .where(Location.kind == "city", WeatherObservation.temp_max_c.is_not(None))
        .group_by(WeatherObservation.observed_on)
        .order_by(WeatherObservation.observed_on)
    ).all()
    return [(d, float(tmax), float(tmin)) for d, tmax, tmin in rows]


def generate_energy_demand(db: Session) -> int:
    """National daily demand_gwh = base × growth × weekday × weather + noise.

    The weather term is the interesting part: cooling load kicks in
    above 22 °C (air conditioning), heating load below 12 °C. This is
    the signal the forecasting model will rediscover in Phase 2.
    """
    weather = _national_daily_weather(db)
    if not weather:
        raise RuntimeError("Ingest weather first: python -m app.cli ingest-weather")

    source = get_or_create_source(db, SOURCE_NAME, SOURCE_DESCRIPTION)
    metric_id = db.scalar(select(EnergyMetric.id).where(EnergyMetric.code == "demand_gwh"))
    rng = random.Random(42)
    rows = []
    for day, tmax, tmin in weather:
        tavg = (tmax + tmin) / 2
        growth = (1 + ANNUAL_GROWTH) ** ((day - date(2023, 1, 1)).days / 365.25)
        cooling = 0.016 * max(0.0, tavg - 22.0)
        heating = 0.010 * max(0.0, 12.0 - tavg)
        value = (
            BASE_DEMAND_GWH * growth * WEEKDAY_FACTORS[day.weekday()]
            * (1 + cooling + heating) + rng.gauss(0, 1.8)
        )
        rows.append({
            "metric_id": metric_id, "region_id": None, "source_id": source.id,
            "period_start": day, "granularity": "daily",
            "value": Decimal(str(round(value, 3))),
        })

    statement = insert(EnergyReading).values(rows)
    statement = statement.on_conflict_do_update(
        constraint="uq_energy_reading",
        set_={"value": statement.excluded.value, "source_id": statement.excluded.source_id},
    )
    with ingestion_run(db, SOURCE_NAME) as run:
        db.execute(statement)
        db.commit()
        # rowcount is unreliable for multi-row UPSERTs on psycopg, so
        # count what we sent rather than what the driver reports
        run.rows_upserted = len(rows)
    return len(rows)


def generate_generation_mix(db: Session) -> int:
    """Monthly generation split (solar/wind/hydro/thermal), in GWh.

    Shares are calibrated to Ember's real 2023–25 averages: wind ~20 %,
    solar seasonal around ~5 %, hydro crushed by drought (~2 %),
    thermal the remainder. Total matches the sum of daily demand that
    month.
    """
    daily = db.execute(
        select(EnergyReading.period_start, EnergyReading.value)
        .join(EnergyMetric)
        .where(EnergyMetric.code == "demand_gwh", EnergyReading.granularity == "daily")
        .order_by(EnergyReading.period_start)
    ).all()
    if not daily:
        raise RuntimeError("Generate demand first.")

    monthly_totals: dict[date, float] = {}
    for day, value in daily:
        key = day.replace(day=1)
        monthly_totals[key] = monthly_totals.get(key, 0.0) + float(value)

    metric_ids = dict(db.execute(select(EnergyMetric.code, EnergyMetric.id)).all())
    source = get_or_create_source(db, SOURCE_NAME, SOURCE_DESCRIPTION)
    rng = random.Random(7)
    rows = []
    for month, total in sorted(monthly_totals.items()):
        # solar peaks in high-irradiance months (March–September)
        solar_share = 0.046 + 0.020 * math.sin((month.month - 1) / 12 * 2 * math.pi - 1.2) + rng.gauss(0, 0.004)
        wind_share = 0.20 + rng.gauss(0, 0.015)
        hydro_share = max(0.004, 0.020 + rng.gauss(0, 0.004))  # drought era
        shares = {
            "solar_gwh": max(0.02, solar_share),
            "wind_gwh": max(0.08, wind_share),
            "hydro_gwh": hydro_share,
        }
        shares["thermal_gwh"] = 1 - sum(shares.values())
        for code, share in shares.items():
            rows.append({
                "metric_id": metric_ids[code], "region_id": None, "source_id": source.id,
                "period_start": month, "granularity": "monthly",
                "value": Decimal(str(round(total * share, 3))),
            })

    statement = insert(EnergyReading).values(rows)
    statement = statement.on_conflict_do_update(
        constraint="uq_energy_reading",
        set_={"value": statement.excluded.value, "source_id": statement.excluded.source_id},
    )
    with ingestion_run(db, SOURCE_NAME) as run:
        db.execute(statement)
        db.commit()
        run.rows_upserted = len(rows)
    return len(rows)


def generate_dam_readings(db: Session) -> int:
    """Daily storage per dam: yesterday + inflow(rain) − outflow(demand, evaporation).

    A one-line water balance, driven by REAL rainfall at each dam's
    location. Coefficients are toy-scale but produce realistic shapes:
    storage jumps after storms, glides down through dry summers.
    """
    source = get_or_create_source(db, SOURCE_NAME, SOURCE_DESCRIPTION)
    rng = random.Random(99)
    total = 0

    with ingestion_run(db, SOURCE_NAME) as run:
        for dam in db.scalars(select(Dam)):
            weather = db.execute(
                select(
                    WeatherObservation.observed_on,
                    WeatherObservation.precipitation_mm,
                    WeatherObservation.temp_max_c,
                )
                .where(WeatherObservation.location_id == dam.location_id)
                .order_by(WeatherObservation.observed_on)
            ).all()
            if not weather:
                continue

            capacity = float(dam.capacity_mcm)
            storage = capacity * DAM_START_FILL.get(dam.name, 0.30)
            # catchment coefficient: mcm of inflow per mm of rain
            catchment = capacity * 0.00045
            rows = []
            for day, precip, tmax in weather:
                inflow = catchment * float(precip or 0) * rng.uniform(0.7, 1.3)
                summer = 1.35 if day.month in (6, 7, 8, 9) else 1.0
                draw = capacity * 0.00075 * summer            # supply + irrigation
                # Rationing: as a reservoir empties, withdrawals are cut
                # back (as happened around Casablanca in the real drought)
                draw *= min(1.0, storage / (capacity * 0.10))
                evaporation = capacity * 0.000012 * max(0.0, float(tmax or 20) - 15)
                storage = min(capacity * 1.05, max(capacity * 0.004, storage + inflow - draw - evaporation))
                rows.append({
                    "dam_id": dam.id, "source_id": source.id, "reading_date": day,
                    "storage_mcm": Decimal(str(round(storage, 2))),
                    "fill_rate_pct": Decimal(str(round(min(110.0, storage / capacity * 100), 2))),
                })

            statement = insert(DamReading).values(rows)
            statement = statement.on_conflict_do_update(
                index_elements=["dam_id", "reading_date"],
                set_={
                    "storage_mcm": statement.excluded.storage_mcm,
                    "fill_rate_pct": statement.excluded.fill_rate_pct,
                    "source_id": statement.excluded.source_id,
                },
            )
            db.execute(statement)
            db.commit()
            total += len(rows)

        run.rows_upserted = total
    return total
