"""Phase 2: train demand models, evaluate honestly, forecast 7 days.

The golden rule demonstrated here: ALWAYS beat a dumb baseline before
trusting a fancy model. Our baseline is seasonal-naive ("demand will
equal last week's same weekday") — surprisingly hard to beat for
weekly-patterned series. The challenger is a gradient-boosted tree
ensemble — with one crucial twist: trees cannot extrapolate, so on a
series growing ~5 %/yr a tree predicting raw GWh caps out at the
training maximum and loses to the baseline. We therefore predict the
RATIO of demand to its trailing 7-day mean (a trend-free target) and
multiply back. Both models are evaluated on the SAME held-out final
60 days
(never random-split time series — the model must not peek at the
future), metrics land in `model_versions`, predictions in `forecasts`.

Future days use REAL Open-Meteo forecast weather, so the 7-day demand
forecast is genuinely weather-aware.
"""

from datetime import date
from decimal import Decimal

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ingestion.weather import fetch_forecast_daily
from app.ml.features import (
    FEATURE_COLUMNS,
    add_calendar_features,
    add_weather_features,
    build_training_frame,
)
from app.models import Forecast, Location, ModelVersion

TEST_DAYS = 60
FORECAST_DAYS = 7


def mape(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean Absolute Percentage Error — 'on average, off by X %'."""
    return float(np.mean(np.abs((actual - predicted) / actual)) * 100)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def train_and_evaluate(db: Session) -> dict:
    """Train baseline + GBM, store both scorecards in model_versions."""
    frame = build_training_frame(db)
    if len(frame) < TEST_DAYS + 90:
        raise RuntimeError("Not enough history — run ingestion first.")

    train, test = frame.iloc[:-TEST_DAYS], frame.iloc[-TEST_DAYS:]
    actual = test["demand"].to_numpy()

    # Baseline: predict last week's same-day demand (the lag7 column)
    baseline_pred = test["lag7"].to_numpy()
    baseline_metrics = {
        "mape_pct": round(mape(actual, baseline_pred), 2),
        "rmse_gwh": round(rmse(actual, baseline_pred), 2),
        "test_days": TEST_DAYS,
    }
    db.add(ModelVersion(
        name="demand-baseline", target="energy_demand",
        algorithm="seasonal_naive_lag7", metrics=baseline_metrics,
    ))

    # Challenger: gradient-boosted trees on calendar + weather + lags.
    # Target is demand / roll7, not raw demand — trend-free, so the
    # tree never has to predict levels it has never seen.
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=42)
    model.fit(train[FEATURE_COLUMNS], train["demand"] / train["roll7"])
    gbm_pred = model.predict(test[FEATURE_COLUMNS]) * test["roll7"].to_numpy()
    gbm_metrics = {
        "mape_pct": round(mape(actual, gbm_pred), 2),
        "rmse_gwh": round(rmse(actual, gbm_pred), 2),
        "test_days": TEST_DAYS,
        "improvement_vs_baseline_pct": round(
            (baseline_metrics["mape_pct"] - mape(actual, gbm_pred))
            / baseline_metrics["mape_pct"] * 100, 1),
    }
    version = ModelVersion(
        name="demand-gbm", target="energy_demand",
        algorithm="hist_gradient_boosting", metrics=gbm_metrics,
    )
    db.add(version)
    db.commit()

    return {"baseline": baseline_metrics, "gbm": gbm_metrics, "model_version_id": version.id}


def _national_weather_outlook(db: Session, start_after: date, days_ahead: int) -> pd.DataFrame:
    """Real Open-Meteo weather for every day after `start_after`, through
    `days_ahead` days beyond today — backfill (recent past) and forecast
    (future) in one continuous, gap-free series, averaged across cities.

    The archive weather feeding `build_training_frame` always lags several
    days behind today (see ARCHIVE_LAG_DAYS), so `start_after` (the last
    day with real data) is itself several days in the past. Backfilling
    that gap with real recent-past weather — rather than jumping straight
    to "tomorrow" — keeps the recursive lag1/lag7/roll7 features aligned
    with what the model was actually trained on.
    """
    cities = list(db.scalars(select(Location).where(Location.kind == "city")))
    past_days = max(0, (date.today() - start_after).days)
    per_day: dict[date, list[tuple[float, float, float]]] = {}
    for city in cities:
        payload = fetch_forecast_daily(
            float(city.latitude), float(city.longitude),
            days=days_ahead + 1, past_days=past_days,
        )
        daily = payload["daily"]
        for i, day_string in enumerate(daily["time"]):
            day = date.fromisoformat(day_string)
            if day <= start_after:
                continue
            per_day.setdefault(day, []).append((
                daily["temperature_2m_max"][i],
                daily["temperature_2m_min"][i],
                daily["precipitation_sum"][i],
            ))
    rows = [
        {
            "ds": day,
            "tmax": float(np.mean([v[0] for v in values])),
            "tmin": float(np.mean([v[1] for v in values])),
            "precip": float(np.mean([v[2] for v in values])),
        }
        for day, values in sorted(per_day.items())
    ]
    return pd.DataFrame(rows)


def forecast_demand(db: Session, days: int = FORECAST_DAYS) -> dict:
    """Retrain on ALL history, then predict `days` future days.

    Multi-step forecasting is recursive: the prediction for tomorrow
    becomes the lag1 feature for the day after, and so on. Because the
    last real data point is itself several days behind today (weather
    archive lag), we first recurse through that gap using real recent-
    past weather to catch lag1/lag7/roll7 up to today — those backfill
    days are never persisted or returned, only the `days` requested
    beyond today are.
    """
    frame = build_training_frame(db)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=42)
    model.fit(frame[FEATURE_COLUMNS], frame["demand"] / frame["roll7"])

    last_known_day = frame["ds"].max()
    outlook = _national_weather_outlook(db, last_known_day, days)
    outlook = add_weather_features(add_calendar_features(outlook))

    version = ModelVersion(
        name="demand-gbm", target="energy_demand",
        algorithm="hist_gradient_boosting",
        metrics={"note": f"full-history refit for {days}-day forecast"},
    )
    db.add(version)
    db.flush()

    demand_history = list(frame["demand"])
    points = []
    for _, row in outlook.iterrows():
        features = row.to_dict()
        features["lag1"] = demand_history[-1]
        features["lag7"] = demand_history[-7]
        features["roll7"] = float(np.mean(demand_history[-7:]))
        ratio = float(model.predict(pd.DataFrame([features])[FEATURE_COLUMNS])[0])
        prediction = ratio * features["roll7"]
        demand_history.append(prediction)  # feeds the next day's lags

        if features["ds"] <= date.today():
            continue  # backfill day: only needed to re-align the lag features

        db.add(Forecast(
            model_version_id=version.id, region_id=None, dam_id=None,
            horizon_date=features["ds"],
            predicted_value=Decimal(str(round(prediction, 3))), unit="GWh",
        ))
        points.append({"horizon_date": features["ds"], "predicted_value": round(prediction, 3)})
        if len(points) >= days:
            break

    db.commit()
    return {"model_version_id": version.id, "points": points}
