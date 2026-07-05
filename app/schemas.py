"""Pydantic schemas — the shapes of API requests and responses.

Separate from the ORM models on purpose: the database layout and the
public API contract evolve independently. `from_attributes=True` lets
FastAPI build these directly from ORM objects.
"""

from datetime import date, datetime

from pydantic import BaseModel, ConfigDict, Field


class ORMSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)


# ---------- reference ----------

class RegionOut(ORMSchema):
    id: int
    code: str
    name: str


# ---------- dams ----------

class DamOut(ORMSchema):
    id: int
    name: str
    basin: str | None
    capacity_mcm: float
    commissioned_year: int | None


class DamStatusOut(BaseModel):
    dam_id: int
    name: str
    basin: str | None
    capacity_mcm: float
    reading_date: date | None
    storage_mcm: float | None
    fill_rate_pct: float | None


class DamHistoryPoint(BaseModel):
    reading_date: date
    storage_mcm: float
    fill_rate_pct: float


# ---------- weather ----------

class WeatherOut(BaseModel):
    location: str
    observed_on: date
    temp_min_c: float | None
    temp_max_c: float | None
    precipitation_mm: float | None
    wind_speed_max_kmh: float | None


# ---------- energy ----------

class EnergyPoint(BaseModel):
    period_start: date
    value: float


class EnergySeriesOut(BaseModel):
    metric: str
    unit: str
    granularity: str
    scope: str  # 'national' or a region name
    points: list[EnergyPoint]


# ---------- forecasting ----------

class ForecastPoint(BaseModel):
    horizon_date: date
    predicted_value: float


class ForecastOut(BaseModel):
    target: str
    unit: str
    model_name: str
    algorithm: str
    generated_at: datetime
    points: list[ForecastPoint]


class TrainResultOut(BaseModel):
    model_version_id: int
    name: str
    algorithm: str
    metrics: dict


# ---------- copilot ----------

class CopilotAsk(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


class CopilotSource(BaseModel):
    title: str
    source_name: str


class CopilotAnswer(BaseModel):
    answer: str
    tools_used: list[str]
    sources: list[CopilotSource]
