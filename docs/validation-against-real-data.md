# Validating the synthetic series against real data

The energy series in this project are generated (`source =
'synthetic-demo'`), which raises the obvious question: *how close are
they to reality?* This document answers it with a reproducible,
month-by-month comparison against **Ember's open monthly electricity
dataset** for Morocco — real published demand and generation-by-fuel
figures, July 2016 through March 2026.

- Source: [Ember, Monthly Electricity Data](https://ember-energy.org/data/monthly-electricity-data/), CC BY 4.0.
- Extract committed at `data/samples/ember_morocco_monthly.csv`
  (monthly demand, generation by fuel, total generation, net imports — TWh).
- Comparison code: `app/validation.py`. Reproduce with:

```bash
python -m app.cli validate
```

## Results (39 overlapping months, 2023-01 .. 2026-03)

```
Demand vs Ember (real):
  level bias:            +3.2%  (synthetic vs real total)
  monthly MAPE:          5.3%
  seasonal shape r:      0.904
  annual growth:         synthetic 5.4%/yr vs real 6.1%/yr

Generation-mix shares (avg over the same window):
  solar    synthetic   4.5%   real   4.6%
  wind     synthetic  19.8%   real  20.6%
  hydro    synthetic   2.1%   real   2.0%
  thermal  synthetic  73.7%   real  72.8%
```

## How the calibration was corrected

The first validation run — against the original calibration, which was
anchored to a widely quoted "~44 TWh/yr" figure — found real gaps:

| Metric | Before | After | Real (Ember) |
|---|---|---|---|
| Demand level bias | **+9.1%** | +3.2% | — |
| Annual growth | 3.4%/yr | 5.4%/yr | 6.1%/yr |
| Wind share | 13.9% | 19.9% | 20.6% |
| Solar share | 5.5% | 4.6% | 4.6% |
| Seasonal shape r | 0.935 | 0.904 | — |

The generator's anchors (`app/ingestion/synthetic.py`) were re-based on
Ember's actual figures: 2023 demand ≈ 40.6 TWh, growth of +5.3% (2024)
and +6.6% (2025), and 2023–25 average fuel shares. The remaining +3.2%
level bias comes from the weather-uplift and noise terms and is left as
is — the point of the exercise is measurement, not curve-fitting the
demo data to zero error.

The high seasonal shape correlation (r ≈ 0.90) is the important
structural result: the synthetic series' seasonality comes from **real
ingested temperatures**, and it reproduces the real summer peaks and
winter troughs without ever having seen the real demand data.

## Scope notes (know these before quoting numbers)

- Ember's "Demand" is *generation + net imports* measured at the grid
  level. National "consumption" figures quoted elsewhere can differ by
  a few percent depending on treatment of losses and self-consumption —
  part of why single-figure anchors like "44 TWh" float around.
- Morocco was a net importer of ~8 TWh over 2023–25 (in the extract as
  `Net Imports`), which is why demand exceeds domestic generation.
- The model's forecasting metrics (see README) are computed on the
  synthetic series; this validation bounds how far that series is from
  reality, it does not make the forecasts "real".

## Consequence for the ML model

Recalibrating to the real ~5.5%/yr growth initially made the gradient
boosting model **lose** to the seasonal-naive baseline (3.3% vs 3.1%
MAPE): trees cannot extrapolate, so on a growing series a tree
predicting raw GWh caps out at the training maximum. The fix — predict
the ratio of demand to its trailing 7-day mean and multiply back
(`app/ml/train.py`) — made the target trend-free and restored a clear
win (2.87% vs 3.44% as of the run of 2026-08-14, `model_versions` id 23; figures shift with the
ingestion window and are versioned in `model_versions`). A textbook
example of why you validate your data *and* keep a baseline.
