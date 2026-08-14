"""Unit tests — pure logic, no database or network needed.

Run with: .venv/bin/pytest
"""

import math
from contextlib import contextmanager
from datetime import date

import numpy as np
import pandas as pd
import pytest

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


class TestHealthEndpoint:
    """The readiness probe must answer, not crash, when Postgres is down.

    Both cases run without a real database: the dependency is overridden
    with a stub session, so these stay in the unit suite.
    """

    @staticmethod
    @contextmanager
    def _client(execute):
        """Yield a TestClient whose get_db returns a stub running `execute`."""
        from fastapi.testclient import TestClient

        from app.database import get_db
        from app.main import app

        class StubSession:
            def execute(self, *args, **kwargs):
                return execute()

        app.dependency_overrides[get_db] = StubSession
        try:
            yield TestClient(app)
        finally:
            app.dependency_overrides.clear()

    def test_healthy_when_database_answers(self):
        with self._client(lambda: None) as client:
            response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "database": "ok"}

    def test_degraded_when_database_is_unreachable(self):
        from sqlalchemy.exc import OperationalError

        def boom():
            raise OperationalError("SELECT 1", {}, Exception("connection refused"))

        with self._client(boom) as client:
            response = client.get("/api/health")
        assert response.status_code == 503
        assert response.json() == {"status": "degraded", "database": "unreachable"}
        # the driver's message must not leak to the caller
        assert "connection refused" not in response.text


class TestCopilotProviderSelection:
    """LLM_PROVIDER routes the loop; each provider guards its own key.

    No network and no database: the no-key guard returns before either is
    touched, which is exactly the path a fresh clone hits.
    """

    @staticmethod
    def _settings(**overrides):
        from app.config import Settings
        defaults = {"gemini_api_key": "", "anthropic_api_key": ""}
        # _env_file=None keeps a developer's real .env out of the test: once a
        # key is pasted there, these assertions must not start passing (or
        # failing) for reasons that have nothing to do with the code.
        return Settings(_env_file=None, **(defaults | overrides))

    def test_defaults_to_gemini(self):
        assert self._settings().llm_provider == "gemini"

    def test_gemini_without_key_explains_itself(self):
        from app.services.copilot import _ask_gemini
        result = _ask_gemini(None, "dam status?", self._settings())
        assert "GEMINI_API_KEY" in result["answer"]
        assert "aistudio.google.com" in result["answer"]
        assert result["tools_used"] == [] and result["sources"] == []

    def test_claude_without_key_explains_itself(self):
        from app.services.copilot import _ask_claude
        result = _ask_claude(None, "dam status?", self._settings(llm_provider="claude"))
        assert "ANTHROPIC_API_KEY" in result["answer"]
        assert "console.anthropic.com" in result["answer"]

    def test_ask_dispatches_on_provider(self, monkeypatch):
        from app.config import Settings
        from app.services import copilot

        seen = []
        monkeypatch.setattr(copilot, "_ask_gemini",
                            lambda db, q, s: seen.append("gemini") or {"answer": ""})
        monkeypatch.setattr(copilot, "_ask_claude",
                            lambda db, q, s: seen.append("claude") or {"answer": ""})

        for provider in ("gemini", "claude"):
            monkeypatch.setattr(copilot, "get_settings",
                                lambda p=provider: Settings(_env_file=None, llm_provider=p))
            copilot.ask(None, "q")
        assert seen == ["gemini", "claude"]

    def test_tool_schemas_convert_to_gemini_declarations_unchanged(self):
        """The existing Anthropic tool schemas are reused verbatim."""
        from google.genai import types

        from app.services.copilot import TOOLS
        for tool in TOOLS:
            decl = types.FunctionDeclaration(
                name=tool["name"], description=tool["description"],
                parameters_json_schema=tool["input_schema"],
            )
            assert decl.name == tool["name"]
            assert decl.parameters_json_schema == tool["input_schema"]


class TestGeminiRetry:
    """Transient 503/429 must be retried; real errors must surface at once."""

    @staticmethod
    def _client(codes):
        """A fake client failing with `codes` in order, then succeeding."""
        from google.genai import errors

        calls = {"n": 0}

        class Models:
            def generate_content(self, **kwargs):
                i = calls["n"]
                calls["n"] += 1
                if i < len(codes):
                    raise errors.APIError(codes[i], {"error": {"message": "boom"}})
                return "OK"

        class Client:
            models = Models()

        return Client(), calls

    def _settings(self, fallbacks=""):
        from app.config import Settings
        return Settings(_env_file=None, gemini_model="m",
                        gemini_fallback_models=fallbacks)

    def test_retries_transient_then_succeeds(self, monkeypatch):
        """5xx is capacity, not quota — the same model is worth retrying."""
        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([503, 500])
        assert copilot._generate_with_retry(client, self._settings(), [], None) == "OK"
        assert calls["n"] == 3  # two failures, one success

    def test_quota_error_does_not_burn_retries_on_a_dead_model(self, monkeypatch):
        """With no fallback configured, 429 should fail fast, not retry 3x."""
        from google.genai import errors

        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([429, 429, 429])
        with pytest.raises(errors.APIError):
            copilot._generate_with_retry(client, self._settings(), [], None)
        assert calls["n"] == 1

    def test_gives_up_after_the_attempt_limit(self, monkeypatch):
        from google.genai import errors

        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([503, 503, 503])
        with pytest.raises(errors.APIError):
            copilot._generate_with_retry(client, self._settings(), [], None)
        assert calls["n"] == copilot._RETRY_ATTEMPTS

    def test_does_not_retry_a_real_error(self, monkeypatch):
        from google.genai import errors

        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([400])  # malformed request — retrying hides it
        with pytest.raises(errors.APIError):
            copilot._generate_with_retry(client, self._settings(), [], None)
        assert calls["n"] == 1

    def test_quota_exhaustion_fails_over_to_the_next_model(self, monkeypatch):
        """429 is per-model-per-day, so the only useful move is another model."""
        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)

        used = []

        class Models:
            def generate_content(self, **kwargs):
                used.append(kwargs["model"])
                if kwargs["model"] == "m":
                    from google.genai import errors
                    raise errors.APIError(429, {"error": {"message": "quota"}})
                return "OK"

        class Client:
            models = Models()

        settings = self._settings(fallbacks="backup-1,backup-2")
        assert copilot._generate_with_retry(Client(), settings, [], None) == "OK"
        # exhausted model tried once (no pointless retries), then failover
        assert used == ["m", "backup-1"]

    def test_retired_model_also_fails_over(self, monkeypatch):
        """404 surfaces at call time when Google retires a model."""
        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([404])
        settings = self._settings(fallbacks="backup-1")
        assert copilot._generate_with_retry(client, settings, [], None) == "OK"
        assert calls["n"] == 2

    def test_raises_when_every_model_is_exhausted(self, monkeypatch):
        from google.genai import errors

        from app.services import copilot
        monkeypatch.setattr(copilot.time, "sleep", lambda s: None)
        client, calls = self._client([429, 429, 429])
        settings = self._settings(fallbacks="backup-1,backup-2")
        with pytest.raises(errors.APIError):
            copilot._generate_with_retry(client, settings, [], None)
        assert calls["n"] == 3  # one attempt per model, no wasted retries

    def test_model_chain_deduplicates(self):
        settings = self._settings(fallbacks="m,backup-1,backup-1")
        assert settings.gemini_model_chain == ["m", "backup-1"]


class TestCheckLLMPreflight:
    """`python -m app.cli check-llm` gates a demo, so its exit code matters."""

    def test_reports_failure_when_gemini_key_missing(self, monkeypatch, capsys):
        from app.cli import check_llm
        from app.config import Settings

        monkeypatch.setattr("app.config.get_settings",
                            lambda: Settings(_env_file=None, llm_provider="gemini",
                                             gemini_api_key=""))
        assert check_llm() == 1
        assert "GEMINI_API_KEY is empty" in capsys.readouterr().out

    def test_reports_failure_when_claude_key_missing(self, monkeypatch, capsys):
        from app.cli import check_llm
        from app.config import Settings

        monkeypatch.setattr("app.config.get_settings",
                            lambda: Settings(_env_file=None, llm_provider="claude",
                                             anthropic_api_key=""))
        assert check_llm() == 1
        assert "ANTHROPIC_API_KEY is empty" in capsys.readouterr().out

    def test_claude_with_key_passes_without_probing(self, monkeypatch, capsys):
        """Claude is paid, so there is no free-tier cap to probe for."""
        from app.cli import check_llm
        from app.config import Settings

        monkeypatch.setattr("app.config.get_settings",
                            lambda: Settings(_env_file=None, llm_provider="claude",
                                             anthropic_api_key="sk-ant-fake"))
        assert check_llm() == 0
        assert "provider: claude" in capsys.readouterr().out


class TestToolArgumentClamping:
    """Tool arguments come from the model — an untrusted boundary."""

    @staticmethod
    def _capture_days():
        """Return (runner, calls) where calls records the days passed through."""
        from app.services import copilot

        calls = []

        class FakeStats:
            @staticmethod
            def energy_series(db, metric_code, granularity, days):
                calls.append(days)
                return {"points": []}

        return copilot, FakeStats, calls

    @pytest.mark.parametrize("given,expected", [
        (120, 120),          # normal
        (10**9, 2000),       # would OverflowError inside timedelta
        (-5, 1),             # nonsense low
        (0, 1),              # off-by-one at the floor
        (2001, 2000),        # just over the HTTP endpoint's ceiling
        ("abc", 120),        # non-numeric -> default
        (None, 120),         # explicit null -> default
    ])
    def test_days_is_clamped(self, monkeypatch, given, expected):
        copilot, FakeStats, calls = self._capture_days()
        monkeypatch.setattr(copilot, "stats", FakeStats)
        copilot._run_tool(None, "get_energy_series",
                          {"metric": "demand_gwh", "granularity": "daily", "days": given}, [])
        assert calls == [expected]
