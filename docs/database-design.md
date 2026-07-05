# TAQA Copilot — Database Design (Phase 1)

## Entity-relationship overview

```
regions ──┬──< locations ──┬──< weather_observations
          │                └──1 dams ──< dam_readings
          ├──< energy_readings >── energy_metrics
          └──< forecasts >── model_versions
                forecasts >── dams        (XOR with regions)

data_sources ──< ingestion_runs
data_sources ──< weather_observations / dam_readings / energy_readings
```

Legend: `──<` = one-to-many, `──1` = one-to-one, `>──` = many-to-one.

## The 11 tables at a glance

| Table | Role | Grows? |
|---|---|---|
| `regions` | Morocco's 12 administrative regions | No (fixed lookup) |
| `locations` | Any mappable point: city, dam site, station | Slowly |
| `data_sources` | Registry of external APIs/sites we ingest from | Slowly |
| `ingestion_runs` | Audit log — one row per pipeline execution | Daily |
| `weather_observations` | Daily weather per location | Daily |
| `dams` | Static facts about each dam | Slowly |
| `dam_readings` | Daily storage + fill rate per dam | Daily |
| `energy_metrics` | Lookup of what we measure (demand, solar, …) | Slowly |
| `energy_readings` | The energy time series itself | Daily/monthly |
| `model_versions` | Every trained model, with its eval metrics | Per training run |
| `forecasts` | Every prediction any model ever made | Per forecast run |

## Design decisions and why

**1. Surrogate keys everywhere (`GENERATED ALWAYS AS IDENTITY`).**
The *natural* key of a dam reading is (dam, date), but we still give
it an `id`. Natural keys make painful foreign keys (composite, wide)
and break if the real world changes (a dam gets renamed). Surrogate
key for identity, UNIQUE constraint on the natural key for integrity
— you get both guarantees.

**2. UNIQUE constraints are the ingestion contract.**
Pipelines re-run: cron fires twice, an API returns overlapping days.
`UNIQUE (dam_id, reading_date)` means the loader can say
`INSERT ... ON CONFLICT (dam_id, reading_date) DO UPDATE ...`
and re-running is harmless (idempotent). Without the constraint,
every retry silently duplicates data.

**3. `NUMERIC`, never `FLOAT`, for measurements.**
Floats are binary approximations: 0.1 + 0.2 ≠ 0.3. For quantities
that get summed and reported (GWh, mcm, mm of rain), NUMERIC stores
exact decimals. `numeric(8,2)` = up to 8 digits, 2 after the point.

**4. CHECK constraints encode physics.**
Negative rainfall, a 300% fill rate, `temp_min > temp_max` — all
impossible, so the schema rejects them at write time. Cheaper to
refuse one bad row than to debug a poisoned forecast later.
(Fill rate allows up to 110% because Moroccan dams do briefly exceed
nominal capacity during floods — a real-data lesson.)

**5. `energy_readings` is a "long" (narrow) table, not a wide one.**
Alternative was one column per metric (`demand_gwh`, `solar_gwh`, …).
Long format wins here: adding a metric is an INSERT into
`energy_metrics`, not an `ALTER TABLE`; and "compare solar vs wind
by month" is a GROUP BY, not a column pivot. Wide format only wins
when the set of measures is fixed forever.

**6. `UNIQUE NULLS NOT DISTINCT` on energy_readings.**
`region_id IS NULL` means "national figure". Standard SQL treats
NULL ≠ NULL, so a plain UNIQUE would happily accept two identical
national rows. `NULLS NOT DISTINCT` (Postgres 15+) closes that hole.

**7. Mutually exclusive foreign keys on `forecasts`.**
A forecast targets a region (regional energy), a dam (water), or the
whole country (both NULL — national energy, mirroring the convention
in `energy_readings`). Two nullable FKs plus
`CHECK (region_id IS NULL OR dam_id IS NULL)` forbids the one
impossible state (both set) — the clean SQL answer to a
"polymorphic" relationship, without giving up FK integrity.
*Design lesson: the first draft used a strict XOR check, which
accidentally made national forecasts unrepresentable. Constraints
must encode the domain, not just look rigorous.*

**8. Provenance is first-class (`data_sources`, `ingestion_runs`).**
Every measurement row carries `source_id`, and every pipeline run is
logged. When a number looks wrong you can trace it to a source and a
run. In consulting terms: the platform is *auditable* — clients care.

**9. `timestamptz` for events, `date` for observations.**
Pipeline runs are instants in time → `timestamptz` (stores UTC,
converts on display). A dam reading is "the value for July 5th"
regardless of timezone → `date`.

**10. Indexes: only where a query pattern demands them.**
Every PK and UNIQUE constraint already carries an index. We add just
three more (`observed_on`, `reading_date`, `horizon_date`) because
"all dams on date X" filters by date without the leading column of
the unique index. Indexes cost write speed — add them for real
query patterns, not by reflex.

## Deliberately postponed

- **Phase 3 RAG tables** (`documents`, `document_chunks` + pgvector
  `embedding` column): needs the pgvector extension and its own
  design pass (chunking strategy, embedding dimensions).
- **Partitioning** `weather_observations` by year: pointless below
  tens of millions of rows. Know it exists; don't do it yet.
