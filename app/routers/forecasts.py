"""Forecast read endpoints.

Training/forecasting runs via the CLI (python -m app.cli train-forecast),
not the API — model training is a batch job, not a web request.
"""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import schemas
from app.database import get_db
from app.models import ModelVersion
from app.services.forecast_read import latest_energy_forecast

router = APIRouter(tags=["forecasting"])


@router.get("/forecasts/energy", response_model=schemas.ForecastOut)
def energy_forecast(db: Session = Depends(get_db)):
    forecast = latest_energy_forecast(db)
    if forecast is None:
        raise HTTPException(status_code=404,
                            detail="no forecast yet — run: python -m app.cli train-forecast")
    return forecast


@router.get("/forecasts/models")
def model_scoreboard(db: Session = Depends(get_db)) -> list[dict]:
    """Every trained model version with its evaluation metrics."""
    versions = db.scalars(select(ModelVersion).order_by(ModelVersion.trained_at.desc())).all()
    return [
        {"id": v.id, "name": v.name, "algorithm": v.algorithm,
         "trained_at": v.trained_at, "metrics": v.metrics}
        for v in versions
    ]
