"""Unit tests — pure logic, no database or network needed.

Run with: .venv/bin/pytest
"""

import math
from datetime import date

import numpy as np
import pandas as pd

from app.ml.features import add_calendar_features, add_weather_features
from app.ml.train import mape, rmse
from app.services.rag import _parse_front_matter, chunk_text


class TestChunking:
    def test_short_text_is_one_chunk(self):
        assert chunk_text("hello world") == ["hello world"]

    def test_long_text_splits_and_overlaps(self):
        paragraphs = [f"Paragraph {i}. " + "word " * 60 for i in range(12)]
        chunks = chunk_text("\n\n".join(paragraphs), max_chars=900, overlap=150)
        assert len(chunks) > 1
        assert all(len(c) <= 900 + 160 for c in chunks)
        # overlap: the tail of chunk N reappears at the head of chunk N+1
        assert chunks[0][-50:] in chunks[1]

    def test_no_empty_chunks(self):
        assert all(c.strip() for c in chunk_text("a\n\n\n\nb\n\nc"))


class TestFrontMatter:
    def test_parses_metadata_and_body(self):
        raw = "---\ntitle: My Doc\nlanguage: en\n---\nThe body text."
        metadata, body = _parse_front_matter(raw)
        assert metadata == {"title": "My Doc", "language": "en"}
        assert body == "The body text."

    def test_no_front_matter_returns_raw(self):
        metadata, body = _parse_front_matter("just text")
        assert metadata == {}
        assert body == "just text"


class TestFeatures:
    def frame(self):
        return pd.DataFrame({
            "ds": [date(2026, 1, 1), date(2026, 7, 1)],
            "tmax": [15.0, 38.0],
            "tmin": [5.0, 24.0],
        })

    def test_calendar_features(self):
        out = add_calendar_features(self.frame())
        assert list(out["month"]) == [1, 7]
        # sin/cos encoding keeps Dec 31 and Jan 1 close together
        assert math.isclose(out["doy_sin"][0] ** 2 + out["doy_cos"][0] ** 2, 1, rel_tol=1e-6)

    def test_weather_features(self):
        out = add_weather_features(self.frame())
        assert out["heating_dd"][0] == 2.0    # tavg 10 → 2 degrees below 12
        assert out["cooling_dd"][0] == 0.0
        assert out["cooling_dd"][1] == 9.0    # tavg 31 → 9 degrees above 22
        assert out["heating_dd"][1] == 0.0


class TestMetrics:
    def test_mape(self):
        actual = np.array([100.0, 200.0])
        predicted = np.array([110.0, 180.0])
        assert math.isclose(mape(actual, predicted), 10.0)  # (10% + 10%) / 2

    def test_rmse_zero_when_perfect(self):
        values = np.array([1.0, 2.0, 3.0])
        assert rmse(values, values) == 0.0


class TestValidation:
    def test_pearson_perfect_and_inverse(self):
        from app.validation import _pearson
        assert math.isclose(_pearson([1, 2, 3], [2, 4, 6]), 1.0)
        assert math.isclose(_pearson([1, 2, 3], [6, 4, 2]), -1.0)

    def test_annual_growth_needs_complete_years(self):
        from app.validation import _annual_growth_pct
        flat_2023 = {f"2023-{m:02d}": 100.0 for m in range(1, 13)}
        assert _annual_growth_pct(flat_2023) is None  # single year → no rate
        grown = flat_2023 | {f"2024-{m:02d}": 110.0 for m in range(1, 13)}
        assert math.isclose(_annual_growth_pct(grown), 10.0)
        # a partial year must not count as an endpoint
        partial = grown | {"2025-01": 500.0}
        assert math.isclose(_annual_growth_pct(partial), 10.0)

    def test_ember_extract_loads_and_covers_demand(self):
        from app.validation import EMBER_CSV, load_ember_monthly
        series = load_ember_monthly(EMBER_CSV)
        assert "Demand" in series and "Total Generation" in series
        # TWh → GWh conversion: 2023 demand ≈ 40,600 GWh
        year_2023 = sum(v for m, v in series["Demand"].items() if m.startswith("2023"))
        assert 38_000 < year_2023 < 43_000
