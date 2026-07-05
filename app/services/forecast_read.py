"""Read helpers for stored forecasts (shared by the API and the copilot)."""

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import Forecast, ModelVersion


def latest_energy_forecast(db: Session) -> dict | None:
    """The most recent national demand forecast run, all horizon days."""
    latest_version_id = db.scalar(
        select(Forecast.model_version_id)
        .where(Forecast.region_id.is_(None), Forecast.dam_id.is_(None))
        .order_by(Forecast.generated_at.desc())
        .limit(1)
    )
    if latest_version_id is None:
        return None
    version = db.get(ModelVersion, latest_version_id)
    rows = db.scalars(
        select(Forecast)
        .where(Forecast.model_version_id == latest_version_id)
        .order_by(Forecast.horizon_date)
    ).all()
    return {
        "target": "national_energy_demand",
        "unit": "GWh",
        "model_name": version.name,
        "algorithm": version.algorithm,
        "generated_at": rows[0].generated_at,
        "points": [
            {"horizon_date": f.horizon_date, "predicted_value": float(f.predicted_value)}
            for f in rows
        ],
    }
