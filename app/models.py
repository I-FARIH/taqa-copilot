"""SQLAlchemy ORM models — the Python mirror of db/schema.sql.

The database schema (db/schema.sql) is the source of truth; these
classes let Python code query and insert rows with type checking.
Each class maps to one table; each attribute to one column.
"""

from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    Numeric,
    SmallInteger,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Region(Base):
    __tablename__ = "regions"

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    code: Mapped[str] = mapped_column(Text, unique=True)
    name: Mapped[str] = mapped_column(Text, unique=True)

    locations: Mapped[list["Location"]] = relationship(back_populates="region")


class Location(Base):
    __tablename__ = "locations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    region_id: Mapped[int] = mapped_column(ForeignKey("regions.id"))
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)  # 'city' | 'dam_site' | 'station'
    latitude: Mapped[Decimal] = mapped_column(Numeric(8, 5))
    longitude: Mapped[Decimal] = mapped_column(Numeric(8, 5))

    region: Mapped[Region] = relationship(back_populates="locations")


class DataSource(Base):
    __tablename__ = "data_sources"

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    base_url: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)


class IngestionRun(Base):
    __tablename__ = "ingestion_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    status: Mapped[str] = mapped_column(Text, default="running")
    rows_upserted: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)


class WeatherObservation(Base):
    __tablename__ = "weather_observations"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id"))
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    observed_on: Mapped[date] = mapped_column(Date)
    temp_min_c: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    temp_max_c: Mapped[Decimal | None] = mapped_column(Numeric(4, 1))
    precipitation_mm: Mapped[Decimal | None] = mapped_column(Numeric(6, 1))
    wind_speed_max_kmh: Mapped[Decimal | None] = mapped_column(Numeric(5, 1))

    location: Mapped[Location] = relationship()


class Dam(Base):
    __tablename__ = "dams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    location_id: Mapped[int] = mapped_column(ForeignKey("locations.id"), unique=True)
    name: Mapped[str] = mapped_column(Text, unique=True)
    basin: Mapped[str | None] = mapped_column(Text)
    capacity_mcm: Mapped[Decimal] = mapped_column(Numeric(8, 2))
    commissioned_year: Mapped[int | None] = mapped_column(SmallInteger)

    location: Mapped[Location] = relationship()
    readings: Mapped[list["DamReading"]] = relationship(back_populates="dam")


class DamReading(Base):
    __tablename__ = "dam_readings"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    dam_id: Mapped[int] = mapped_column(ForeignKey("dams.id"))
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    reading_date: Mapped[date] = mapped_column(Date)
    storage_mcm: Mapped[Decimal] = mapped_column(Numeric(8, 2))
    fill_rate_pct: Mapped[Decimal] = mapped_column(Numeric(5, 2))

    dam: Mapped[Dam] = relationship(back_populates="readings")


class EnergyMetric(Base):
    __tablename__ = "energy_metrics"

    id: Mapped[int] = mapped_column(SmallInteger, primary_key=True)
    code: Mapped[str] = mapped_column(Text, unique=True)
    description: Mapped[str] = mapped_column(Text)
    unit: Mapped[str] = mapped_column(Text)


class EnergyReading(Base):
    __tablename__ = "energy_readings"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    metric_id: Mapped[int] = mapped_column(ForeignKey("energy_metrics.id"))
    region_id: Mapped[int | None] = mapped_column(ForeignKey("regions.id"))  # NULL = national
    source_id: Mapped[int] = mapped_column(ForeignKey("data_sources.id"))
    period_start: Mapped[date] = mapped_column(Date)
    granularity: Mapped[str] = mapped_column(Text)  # 'daily' | 'monthly' | 'yearly'
    value: Mapped[Decimal] = mapped_column(Numeric(12, 3))

    metric: Mapped[EnergyMetric] = relationship()


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(Text)
    target: Mapped[str] = mapped_column(Text)  # 'energy_demand' | 'dam_storage'
    algorithm: Mapped[str] = mapped_column(Text)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    metrics: Mapped[dict | None] = mapped_column(JSONB)


class Forecast(Base):
    __tablename__ = "forecasts"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id"))
    region_id: Mapped[int | None] = mapped_column(ForeignKey("regions.id"))
    dam_id: Mapped[int | None] = mapped_column(ForeignKey("dams.id"))
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    horizon_date: Mapped[date] = mapped_column(Date)
    predicted_value: Mapped[Decimal] = mapped_column(Numeric(12, 3))
    unit: Mapped[str] = mapped_column(Text)

    model_version: Mapped[ModelVersion] = relationship()


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    title: Mapped[str] = mapped_column(Text, unique=True)
    source_name: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str | None] = mapped_column(Text)
    published_year: Mapped[int | None] = mapped_column(SmallInteger)
    language: Mapped[str] = mapped_column(Text, default="fr")
    added_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    chunks: Mapped[list["DocumentChunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    document_id: Mapped[int] = mapped_column(ForeignKey("documents.id"))
    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    # `embedding` and `tsv` columns exist in the DB but are managed by
    # Postgres / future embedding jobs, so the ORM doesn't map them.

    document: Mapped[Document] = relationship(back_populates="chunks")
