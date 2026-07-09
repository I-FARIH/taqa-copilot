# What is a half-point MAPE improvement worth?

The README reports the forecasting result as "~2.9% MAPE vs ~3.4% for
the baseline" (exact figures per run are versioned in
`model_versions`; the run used below scored 2.87% vs 3.40%). This page
translates that into operational and monetary
terms — the "so what" a decision-maker will ask
for. It is an **illustrative sizing exercise**: the demand series is
calibrated-synthetic, and the cost assumptions are stated so they can
be challenged line by line.

## From percentage points to energy

| Quantity | Value | Source |
|---|---|---|
| Morocco electricity demand, 2025 | ~45.6 TWh/yr ≈ 125 GWh/day | Ember (real), `data/samples/` |
| Baseline forecast error (seasonal naive) | 3.40% MAPE | 60-day holdout, `model_versions` |
| Model forecast error (GBM, trend-free target) | 2.87% MAPE | same holdout |
| Error reduction | **0.53 points ≈ 0.66 GWh/day ≈ 240 GWh/yr** | 0.53% × 125 GWh/day |

For scale: 240 GWh is roughly the annual consumption of a Moroccan city
of ~200,000 people, and 0.53% of Morocco's ~7.9 GW record peak load is
**~40 MW** of reserve capacity that no longer has to cover forecast
uncertainty.

## From energy to dirhams

A day-ahead forecast miss is settled with the most expensive options on
the system: dispatching thermal peakers, buying on the Spain
interconnection at spot prices, or (for over-forecasts) running plants
that weren't needed. The cost of a miss is therefore the **premium of
balancing energy over scheduled energy**, not the full energy price.

Assumptions (each one adjustable):

- Balancing premium: **200–400 MAD/MWh** (~$20–40) — the typical spread
  between baseload coal/renewables and peaker/import marginal cost.
- Share of avoided error that would actually have incurred the premium:
  **50%** (some misses net out within the day or fall in low-cost hours).

**Estimated value: 240,000 MWh × 50% × 200–400 MAD/MWh ≈ 24–48 MMAD/yr
(~$2.5–5M/yr)** from the forecasting improvement alone — against a
marginal cost of near zero once the data pipeline exists, since the
model is scikit-learn on features already in the database.

Sensitivity: the estimate scales linearly in both assumptions. Even the
most conservative corner (100 MAD/MWh premium, 25% incidence) is still
~6 MMAD/yr; demand growth of ~6%/yr (real, Ember) grows the base every
year.

## Value beyond the forecast number

- **Drought early warning**: the dam-storage view turns scattered fill
  rates into a single screen. Casablanca's 2023–24 rationing showed the
  cost of reacting late; earlier visibility is measured in avoided
  emergency measures, not MWh.
- **Decision latency**: the copilot answers "what was demand doing last
  Ramadan?"-class questions in seconds with cited sources, replacing
  analyst hours spent locating and reconciling figures — and refuses to
  invent numbers, which is what makes it usable in an official setting.
- **Auditability as a feature**: every series carries provenance, every
  model version carries its metrics, every ingestion run is logged.
  That is the difference between a demo and something a utility could
  actually adopt.

## The honest caveat

These figures demonstrate *how the value case is built*, on a demand
series whose realism is itself measured (level within ~3%, seasonal
shape r ≈ 0.90 vs real data — see
`validation-against-real-data.md`). A real engagement would re-run the
same pipeline on the utility's metered demand and its actual balancing
costs; the point of this project is that the pipeline, the validation
habit, and the framing are already in place.
