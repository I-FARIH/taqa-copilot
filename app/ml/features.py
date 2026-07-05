"""Feature engineering: turn database rows into a model-ready table.

The model predicts national daily electricity demand from three
families of signal:
  * calendar  — weekday, month, position in the year (as sin/cos so
                Dec 31 and Jan 1 are neighbours, not opposite ends)
  * weather   — national average temperatures, cooling/heating
                degree-days (demand responds to AC and heating load)
  * history   — demand 1 and 7 days ago, 7-day rolling mean
                (yesterday is the single best predictor of today)
"""

import math
from datetime import date

import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import EnergyMetric, EnergyReading, Location, WeatherObservation

FEATURE_COLUMNS = [
    "dow", "month", "doy_sin", "doy_cos",
    "tmax", "tmin", "cooling_dd", "heating_dd",
    "lag1", "lag7", "roll7",
]


def national_weather_frame(db: Session) -> pd.DataFrame:
    """Daily national-average weather across city locations."""
    rows = db.execute(
        select(
            WeatherObservation.observed_on.label("ds"),
            func.avg(WeatherObservation.temp_max_c).label("tmax"),
            func.avg(WeatherObservation.temp_min_c).label("tmin"),
            func.avg(WeatherObservation.precipitation_mm).label("precip"),
        )
        .join(Location)
        .where(Location.kind == "city", WeatherObservation.temp_max_c.is_not(None))
        .group_by(WeatherObservation.observed_on)
        .order_by(WeatherObservation.observed_on)
    ).all()
    frame = pd.DataFrame(rows, columns=["ds", "tmax", "tmin", "precip"])
    frame[["tmax", "tmin", "precip"]] = frame[["tmax", "tmin", "precip"]].astype(float)
    return frame


def demand_frame(db: Session) -> pd.DataFrame:
    rows = db.execute(
        select(EnergyReading.period_start.label("ds"), EnergyReading.value.label("demand"))
        .join(EnergyMetric)
        .where(
            EnergyMetric.code == "demand_gwh",
            EnergyReading.granularity == "daily",
            EnergyReading.region_id.is_(None),
        )
        .order_by(EnergyReading.period_start)
    ).all()
    frame = pd.DataFrame(rows, columns=["ds", "demand"])
    frame["demand"] = frame["demand"].astype(float)
    return frame


def add_calendar_features(frame: pd.DataFrame) -> pd.DataFrame:
    ds = pd.to_datetime(frame["ds"])
    frame["dow"] = ds.dt.dayofweek
    frame["month"] = ds.dt.month
    doy = ds.dt.dayofyear
    frame["doy_sin"] = (2 * math.pi * doy / 365.25).apply(math.sin)
    frame["doy_cos"] = (2 * math.pi * doy / 365.25).apply(math.cos)
    return frame


def add_weather_features(frame: pd.DataFrame) -> pd.DataFrame:
    tavg = (frame["tmax"] + frame["tmin"]) / 2
    frame["cooling_dd"] = (tavg - 22).clip(lower=0)   # degrees above AC threshold
    frame["heating_dd"] = (12 - tavg).clip(lower=0)   # degrees below heating threshold
    return frame


def build_training_frame(db: Session) -> pd.DataFrame:
    """Join demand + weather, add all features, drop warm-up rows."""
    frame = demand_frame(db).merge(national_weather_frame(db), on="ds", how="inner")
    frame = add_calendar_features(frame)
    frame = add_weather_features(frame)
    frame["lag1"] = frame["demand"].shift(1)
    frame["lag7"] = frame["demand"].shift(7)
    frame["roll7"] = frame["demand"].shift(1).rolling(7).mean()
    return frame.dropna().reset_index(drop=True)


def future_feature_rows(
    history: pd.DataFrame, future_weather: list[dict]
) -> tuple[pd.DataFrame, list[date]]:
    """Build feature rows for future days, one at a time.

    Lag features for day t+2 depend on the *prediction* for t+1, so
    the caller fills predictions back in and calls us again — this is
    recursive multi-step forecasting.
    Here we prepare the calendar/weather part for all future days.
    """
    frame = pd.DataFrame(future_weather)  # columns: ds, tmax, tmin, precip
    frame = add_calendar_features(frame)
    frame = add_weather_features(frame)
    return frame, list(frame["ds"])
