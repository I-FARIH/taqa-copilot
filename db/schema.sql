-- ============================================================
-- TAQA Copilot — Phase 1 database schema
-- Target: PostgreSQL 16 (needs 15+ for UNIQUE NULLS NOT DISTINCT)
--
-- Design rules used throughout:
--   * Every table gets a surrogate integer primary key (IDENTITY).
--   * Every time series gets a UNIQUE constraint on its natural key
--     (entity + date) so ingestion can UPSERT and stay idempotent.
--   * Measurements use NUMERIC, never FLOAT (exact decimals).
--   * CHECK constraints encode physical reality (a dam can't hold
--     a negative volume) so bad data dies at the door.
-- ============================================================

BEGIN;

-- ------------------------------------------------------------
-- 1. Reference geography
-- ------------------------------------------------------------

-- Morocco's 12 administrative regions. Small, stable lookup table.
CREATE TABLE regions (
    id      smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code    text NOT NULL UNIQUE,   -- ISO 3166-2 style, e.g. 'MA-06'
    name    text NOT NULL UNIQUE    -- e.g. 'Casablanca-Settat'
);

-- Any point on the map we attach data to: a city we pull weather
-- for, a dam site, a measuring station. One table for all of them
-- so weather ingestion doesn't care what kind of place it is.
CREATE TABLE locations (
    id          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    region_id   smallint NOT NULL REFERENCES regions(id),
    name        text NOT NULL,
    kind        text NOT NULL CHECK (kind IN ('city', 'dam_site', 'station')),
    latitude    numeric(8,5) NOT NULL CHECK (latitude  BETWEEN -90  AND 90),
    longitude   numeric(8,5) NOT NULL CHECK (longitude BETWEEN -180 AND 180),
    UNIQUE (name, kind)
);

-- ------------------------------------------------------------
-- 2. Provenance — where every number came from
-- ------------------------------------------------------------

CREATE TABLE data_sources (
    id          smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name        text NOT NULL UNIQUE,   -- 'open-meteo', 'ministere-equipement-eau', ...
    base_url    text,
    description text
);

-- Audit log: one row per pipeline execution. When a chart looks
-- wrong in March 2027, this table tells you which run wrote the
-- data and whether it finished cleanly.
CREATE TABLE ingestion_runs (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id     smallint NOT NULL REFERENCES data_sources(id),
    started_at    timestamptz NOT NULL DEFAULT now(),
    finished_at   timestamptz,
    status        text NOT NULL DEFAULT 'running'
                  CHECK (status IN ('running', 'succeeded', 'failed')),
    rows_upserted integer,
    error_message text,
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);

-- ------------------------------------------------------------
-- 3. Weather (feeds both water and energy forecasting)
-- ------------------------------------------------------------

CREATE TABLE weather_observations (
    id                  bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    location_id         integer  NOT NULL REFERENCES locations(id),
    source_id           smallint NOT NULL REFERENCES data_sources(id),
    observed_on         date NOT NULL,
    temp_min_c          numeric(4,1),
    temp_max_c          numeric(4,1),
    precipitation_mm    numeric(6,1) CHECK (precipitation_mm >= 0),
    wind_speed_max_kmh  numeric(5,1) CHECK (wind_speed_max_kmh >= 0),
    CHECK (temp_min_c IS NULL OR temp_max_c IS NULL OR temp_min_c <= temp_max_c),
    UNIQUE (location_id, observed_on)   -- one row per place per day → UPSERT key
);

CREATE INDEX idx_weather_observed_on ON weather_observations (observed_on);

-- ------------------------------------------------------------
-- 4. Water: dams and their daily fill levels
-- ------------------------------------------------------------

CREATE TABLE dams (
    id                integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    location_id       integer NOT NULL UNIQUE REFERENCES locations(id),
    name              text NOT NULL UNIQUE,       -- e.g. 'Al Massira'
    basin             text,                       -- e.g. 'Oum Er-Rbia'
    capacity_mcm      numeric(8,2) NOT NULL CHECK (capacity_mcm > 0),
    commissioned_year smallint
);

CREATE TABLE dam_readings (
    id            bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dam_id        integer  NOT NULL REFERENCES dams(id),
    source_id     smallint NOT NULL REFERENCES data_sources(id),
    reading_date  date NOT NULL,
    storage_mcm   numeric(8,2) NOT NULL CHECK (storage_mcm >= 0),
    -- Fill rate can briefly exceed 100% during floods, so allow to 110.
    fill_rate_pct numeric(5,2) NOT NULL CHECK (fill_rate_pct BETWEEN 0 AND 110),
    UNIQUE (dam_id, reading_date)
);

CREATE INDEX idx_dam_readings_date ON dam_readings (reading_date);

-- ------------------------------------------------------------
-- 5. Energy: one flexible time series for many metrics
-- ------------------------------------------------------------

-- Lookup of what we measure ('demand_gwh', 'solar_gwh', ...).
-- Adding a new metric later = one INSERT, zero schema changes.
CREATE TABLE energy_metrics (
    id          smallint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    code        text NOT NULL UNIQUE,
    description text NOT NULL,
    unit        text NOT NULL
);

CREATE TABLE energy_readings (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    metric_id    smallint NOT NULL REFERENCES energy_metrics(id),
    region_id    smallint REFERENCES regions(id),   -- NULL = national figure
    source_id    smallint NOT NULL REFERENCES data_sources(id),
    period_start date NOT NULL,
    granularity  text NOT NULL CHECK (granularity IN ('daily', 'monthly', 'yearly')),
    value        numeric(12,3) NOT NULL,
    -- NULLS NOT DISTINCT: without it, Postgres treats two NULL
    -- region_ids as different, letting duplicate national rows in.
    -- Named explicitly so application UPSERTs can reference it.
    CONSTRAINT uq_energy_reading
        UNIQUE NULLS NOT DISTINCT (metric_id, region_id, period_start, granularity)
);

-- ------------------------------------------------------------
-- 6. Forecasting (Phase 2 writes here; schema ready from day one)
-- ------------------------------------------------------------

CREATE TABLE model_versions (
    id         integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name       text NOT NULL,                     -- 'demand-gbm'
    target     text NOT NULL CHECK (target IN ('energy_demand', 'dam_storage')),
    algorithm  text NOT NULL,                     -- 'seasonal_baseline', 'gradient_boosting'
    trained_at timestamptz NOT NULL DEFAULT now(),
    metrics    jsonb,                             -- {"mape": 4.2, "rmse": ...}
    UNIQUE (name, trained_at)
);

CREATE TABLE forecasts (
    id               bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version_id integer NOT NULL REFERENCES model_versions(id),
    -- Scope: a region (regional energy), a dam (water), or BOTH NULL
    -- for a national figure — but never both set at once.
    region_id        smallint REFERENCES regions(id),
    dam_id           integer  REFERENCES dams(id),
    generated_at     timestamptz NOT NULL DEFAULT now(),
    horizon_date     date NOT NULL,               -- the day being predicted
    predicted_value  numeric(12,3) NOT NULL,
    unit             text NOT NULL,
    CHECK (region_id IS NULL OR dam_id IS NULL)
);

CREATE INDEX idx_forecasts_horizon ON forecasts (horizon_date);

-- ------------------------------------------------------------
-- 7. Knowledge base for the GenAI copilot (RAG)
-- ------------------------------------------------------------

CREATE TABLE documents (
    id             integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    title          text NOT NULL UNIQUE,
    source_name    text NOT NULL,          -- publisher, e.g. 'MEM' (Ministry of Energy)
    source_url     text,
    published_year smallint,
    language       text NOT NULL DEFAULT 'fr' CHECK (language IN ('fr', 'en', 'ar')),
    added_at       timestamptz NOT NULL DEFAULT now()
);

-- Documents are split into overlapping chunks; retrieval finds the
-- most relevant chunks, and the LLM answers grounded in them.
CREATE TABLE document_chunks (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    document_id integer NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index integer NOT NULL,
    content     text NOT NULL,
    -- Postgres builds and maintains this search index column itself.
    -- 'simple' config = language-neutral (our docs mix FR and EN).
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('simple', content)) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX idx_chunks_tsv ON document_chunks USING gin (tsv);

-- Retrieval runs on full-text search (tsv above). If the pgvector
-- extension is available, ALSO add an embedding column — the upgrade
-- path to semantic search — without failing on plain postgres images.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_available_extensions WHERE name = 'vector') THEN
        CREATE EXTENSION IF NOT EXISTS vector;
        EXECUTE 'ALTER TABLE document_chunks ADD COLUMN embedding vector(1024)';
    END IF;
END $$;

COMMIT;
