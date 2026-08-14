"""Health, reference data, dams, weather, and energy endpoints.

Endpoints stay deliberately thin: parse/validate input, call a
service function, shape the response. All query logic lives in
app/services/stats.py.
"""

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import schemas
from app.database import get_db
from app.models import Dam, Region
from app.services import stats

router = APIRouter()


@router.get("/health", tags=["system"])
def health(db: Session = Depends(get_db)):
    """Readiness probe: reports database reachability instead of crashing.

    A monitoring probe needs a structured answer, not a stack trace, so an
    unreachable database returns 503 with the same shape as the healthy
    response. The driver's error text is deliberately not echoed back — it
    can carry connection details a public endpoint should not expose.
    """
    try:
        db.execute(text("SELECT 1"))
    except SQLAlchemyError:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "database": "unreachable"},
        )
    return {"status": "ok", "database": "ok"}


@router.get("/regions", response_model=list[schemas.RegionOut], tags=["reference"])
def list_regions(db: Session = Depends(get_db)):
    return db.scalars(select(Region).order_by(Region.code)).all()


@router.get("/dams", response_model=list[schemas.DamOut], tags=["water"])
def list_dams(db: Session = Depends(get_db)):
    return db.scalars(select(Dam).order_by(Dam.capacity_mcm.desc())).all()


@router.get("/dams/status", response_model=list[schemas.DamStatusOut], tags=["water"])
def dams_status(db: Session = Depends(get_db)):
    return stats.dam_status(db)


@router.get("/dams/{dam_id}/history", response_model=list[schemas.DamHistoryPoint], tags=["water"])
def dam_history(dam_id: int, days: int = Query(default=365, ge=1, le=2000),
                db: Session = Depends(get_db)):
    if db.get(Dam, dam_id) is None:
        raise HTTPException(status_code=404, detail="dam not found")
    return stats.dam_history(db, dam_id, days)


@router.get("/weather/latest", response_model=list[schemas.WeatherOut], tags=["weather"])
def weather_latest(location: str | None = None, db: Session = Depends(get_db)):
    return stats.latest_weather(db, location)


@router.get("/energy/{metric_code}", response_model=schemas.EnergySeriesOut, tags=["energy"])
def energy_series(
    metric_code: str,
    granularity: str = Query(default="daily", pattern="^(daily|monthly|yearly)$"),
    days: int = Query(default=365, ge=1, le=2000),
    db: Session = Depends(get_db),
):
    series = stats.energy_series(db, metric_code, granularity, days)
    if series is None:
        raise HTTPException(status_code=404, detail=f"unknown metric '{metric_code}'")
    return series
