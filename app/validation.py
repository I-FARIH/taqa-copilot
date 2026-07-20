"""Validate the synthetic demo series against real published statistics.

The demand and generation-mix series are generated (source =
'synthetic-demo'), so the obvious question is: how far are they from
reality? This module answers it with numbers instead of hand-waving,
by comparing the database series against Ember's open monthly
electricity dataset for Morocco (https://ember-energy.org/data/,
CC BY 4.0), a small extract of which ships in
data/samples/ember_morocco_monthly.csv.

Scope note: Ember's "Demand" is generation + net imports measured at
the grid level; national consumption figures quoted elsewhere can
differ by a few percent depending on how losses and self-consumption
are counted. The comparison below is still the right order-of-
magnitude check: level bias, growth rate, seasonal shape, and fuel-mix
shares.

Run with:  python -m app.cli validate
"""

import calendar
import csv
import math
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import EnergyMetric, EnergyReading

EMBER_CSV = Path(__file__).resolve().parent.parent / "data" / "samples" / "ember_morocco_monthly.csv"

THERMAL_FUELS = ("Coal", "Gas", "Other Fossil")
MIX_PAIRS = [  # (our metric code, Ember variable(s))
    ("solar_gwh", ("Solar",)),
    ("wind_gwh", ("Wind",)),
    ("hydro_gwh", ("Hydro",)),
    ("thermal_gwh", THERMAL_FUELS),
]


def load_ember_monthly(csv_path: Path = EMBER_CSV) -> dict[str, dict[str, float]]:
    """{variable: {'YYYY-MM': GWh}} from the Ember extract (TWh → GWh)."""
    series: dict[str, dict[str, float]] = defaultdict(dict)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            series[row["variable"]][row["month"]] = float(row["value"]) * 1000.0
    return dict(series)


def _synthetic_monthly_demand(db: Session) -> dict[str, float]:
    """Synthetic daily demand summed into {'YYYY-MM': GWh}, complete months only.

    The weather window can start or end mid-month; a partial month would
    look like a demand crash, so those edges are dropped.
    """
    rows = db.execute(
        select(EnergyReading.period_start, EnergyReading.value)
        .join(EnergyMetric)
        .where(EnergyMetric.code == "demand_gwh", EnergyReading.granularity == "daily")
    ).all()
    monthly: dict[str, float] = defaultdict(float)
    days: dict[str, int] = defaultdict(int)
    for day, value in rows:
        key = day.strftime("%Y-%m")
        monthly[key] += float(value)
        days[key] += 1
    return {
        m: total for m, total in monthly.items()
        if days[m] >= calendar.monthrange(int(m[:4]), int(m[5:7]))[1]
    }


def _synthetic_mix_shares(db: Session, months: set[str]) -> dict[str, float]:
    """Average monthly share per source, from the monthly mix rows in `months`.

    Windowed to the same overlap as the demand comparison — otherwise this
    silently averages in synthetic months Ember has no data for yet, which
    skews the average (solar's share is seasonal) and drifts further every
    month the synthetic series outruns the Ember extract.
    """
    rows = db.execute(
        select(EnergyMetric.code, EnergyReading.period_start, EnergyReading.value)
        .join(EnergyMetric)
        .where(EnergyReading.granularity == "monthly")
    ).all()
    by_month: dict[str, dict[str, float]] = defaultdict(dict)
    for code, month, value in rows:
        key = month.strftime("%Y-%m")
        if key in months:
            by_month[key][code] = float(value)
    shares: dict[str, list[float]] = defaultdict(list)
    for values in by_month.values():
        total = sum(values.values())
        if total > 0:
            for code, value in values.items():
                shares[code].append(value / total)
    return {code: sum(v) / len(v) for code, v in shares.items() if v}


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    return cov / (sx * sy) if sx and sy else float("nan")


def _annual_growth_pct(monthly: dict[str, float]) -> float | None:
    """Compound growth between the first and last complete calendar years."""
    yearly: dict[str, list[float]] = defaultdict(list)
    for month, value in monthly.items():
        yearly[month[:4]].append(value)
    complete = {y: sum(v) for y, v in yearly.items() if len(v) == 12}
    if len(complete) < 2:
        return None
    years = sorted(complete)
    first, last = years[0], years[-1]
    span = int(last) - int(first)
    return ((complete[last] / complete[first]) ** (1 / span) - 1) * 100


def validate_against_ember(db: Session, csv_path: Path = EMBER_CSV) -> dict:
    """Compare synthetic demand + mix to Ember's real Morocco data.

    Returns a dict of metrics; raises if there is no overlap to compare.
    """
    ember = load_ember_monthly(csv_path)
    synthetic = _synthetic_monthly_demand(db)

    months = sorted(set(synthetic) & set(ember.get("Demand", {})))
    if len(months) < 6:
        raise RuntimeError("Fewer than 6 overlapping months — generate synthetic data first.")

    ours = [synthetic[m] for m in months]
    real = [ember["Demand"][m] for m in months]
    level_bias_pct = (sum(ours) / sum(real) - 1) * 100
    monthly_mape = sum(abs(o - r) / r for o, r in zip(ours, real)) / len(months) * 100
    shape_r = _pearson(ours, real)

    demand = {
        "months_compared": len(months),
        "first_month": months[0],
        "last_month": months[-1],
        "level_bias_pct": round(level_bias_pct, 1),
        "monthly_mape_pct": round(monthly_mape, 1),
        "seasonal_shape_r": round(shape_r, 3),
        "synthetic_growth_pct_yr": _annual_growth_pct({m: synthetic[m] for m in months}),
        "real_growth_pct_yr": _annual_growth_pct({m: ember["Demand"][m] for m in months}),
    }

    # Fuel-mix shares over the same overlap window.
    total_gen = ember["Total Generation"]
    mix = {}
    our_shares = _synthetic_mix_shares(db, set(months))
    for code, ember_vars in MIX_PAIRS:
        real_share = [
            sum(ember[v].get(m, 0.0) for v in ember_vars) / total_gen[m]
            for m in months if m in total_gen and total_gen[m] > 0
        ]
        if real_share and code in our_shares:
            mix[code] = {
                "synthetic_share_pct": round(our_shares[code] * 100, 1),
                "real_share_pct": round(sum(real_share) / len(real_share) * 100, 1),
            }

    return {"demand": demand, "generation_mix": mix}


def print_report(results: dict) -> None:
    d = results["demand"]
    print(f"Demand vs Ember (real), {d['first_month']} .. {d['last_month']} "
          f"({d['months_compared']} months):")
    print(f"  level bias:            {d['level_bias_pct']:+.1f}%  (synthetic vs real total)")
    print(f"  monthly MAPE:          {d['monthly_mape_pct']:.1f}%")
    print(f"  seasonal shape r:      {d['seasonal_shape_r']:.3f}")
    if d["synthetic_growth_pct_yr"] is not None and d["real_growth_pct_yr"] is not None:
        print(f"  annual growth:         synthetic {d['synthetic_growth_pct_yr']:.1f}%/yr "
              f"vs real {d['real_growth_pct_yr']:.1f}%/yr")
    print("Generation-mix shares (avg over the same window):")
    for code, row in results["generation_mix"].items():
        name = code.replace("_gwh", "")
        print(f"  {name:8s} synthetic {row['synthetic_share_pct']:5.1f}%   "
              f"real {row['real_share_pct']:5.1f}%")
