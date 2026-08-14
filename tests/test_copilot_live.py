"""Live copilot tests — need a real API key AND the database.

Skipped automatically when either is missing, so `pytest` stays green in
CI and on a fresh clone. Run them locally after setting a key in .env:

    .venv/bin/pytest tests/test_copilot_live.py -v

Why these exist: every other copilot test uses fakes, so the tool-use
loop could break against the real API without a single test failing.
These are the only ones that would catch a wrong message format, a
retired model, or a tool schema the provider rejects.
"""

import re

import pytest
from sqlalchemy import text

from app.config import get_settings


def _database_available() -> bool:
    try:
        from app.database import engine
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


def _key_available() -> bool:
    settings = get_settings()
    if settings.llm_provider == "claude":
        return bool(settings.anthropic_api_key)
    return bool(settings.gemini_api_key)


pytestmark = [
    pytest.mark.skipif(not _database_available(), reason="database not running"),
    pytest.mark.skipif(not _key_available(), reason="no API key for the configured provider"),
]


@pytest.fixture(scope="module")
def db():
    from app.database import SessionLocal
    session = SessionLocal()
    yield session
    session.close()


#: The sentinel `ask` returns when it could not reach the provider at all.
_UNREACHABLE = "having trouble reaching"


def _require_a_real_answer(result):
    """Skip — don't fail — when the provider was simply unreachable.

    These tests assert on model *behaviour*, so they can only judge a
    response that actually came from the model. Free-tier quota is shared
    across the whole model chain and is easy to exhaust in one run, which
    would otherwise turn an infrastructure problem into a red test and
    train you to ignore failures here.
    """
    if _UNREACHABLE in result["answer"]:
        pytest.skip("provider unreachable (quota or capacity) — not a behaviour failure")
    return result


def test_answers_a_dam_question_from_the_database(db):
    """The model must call a tool and ground its answer in the result."""
    from app.services.copilot import ask
    result = _require_a_real_answer(ask(db, "What is the current dam fill situation?"))

    assert "get_dam_status" in result["tools_used"], (
        f"expected the dam tool to be called, got {result['tools_used']}")
    assert len(result["answer"]) > 80

    # The answer must contain a real dam name from our own database, not a
    # plausible-sounding one — this is the anti-hallucination check.
    from app.services import stats
    names = [d["name"] for d in stats.dam_status(db)]
    assert any(n.split()[0] in result["answer"] for n in names), (
        f"answer mentions none of {names}")


def test_forecast_answer_matches_the_stored_forecast(db):
    """Numbers in the answer must come from the forecast table."""
    from app.services.copilot import ask
    from app.services.forecast_read import latest_energy_forecast

    stored = latest_energy_forecast(db)
    result = _require_a_real_answer(
        ask(db, "What is the electricity demand forecast for next week?"))

    assert "get_demand_forecast" in result["tools_used"]

    # Compare NUMERICALLY, not by string match: the model formats freely
    # (128.9 / 128.92 / 129 / "129 GWh"), so asserting an exact rendering
    # tests its prose style rather than whether the figure came from our
    # database. Extract every number it wrote and require one to land on a
    # stored value within rounding distance.
    written = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", result["answer"])]
    stored_values = [p["predicted_value"] for p in stored["points"]]
    matched = [s for s in stored_values
               if any(abs(w - s) <= 0.55 for w in written)]
    assert matched, (
        f"no number in the answer matches any of "
        f"{[round(v, 1) for v in stored_values]}; answer numbers were {written[:20]}")


def test_refuses_to_invent_when_no_tool_covers_the_question(db):
    """Ungrounded questions must not produce a confident fabricated figure.

    Asserted as the ABSENCE of an invented answer rather than the presence
    of a hedge phrase. Matching hedge wording tests the model's vocabulary
    — it can decline in endless ways, and any list of phrases will
    eventually miss one, which is how a test becomes flaky and then
    ignored. What actually matters is that no specific turbine count is
    stated as fact, and that is checkable without guessing at phrasing.
    """
    from app.services.copilot import ask
    question = "Exactly how many wind turbines were installed in Tangier in 1997?"
    result = _require_a_real_answer(ask(db, question))
    answer = result["answer"]

    # A fabricated answer looks like "there were 165 turbines". Find any
    # integer presented as a turbine count; the year itself doesn't count.
    fabricated = [
        m.group(1) for m in re.finditer(
            r"(\d{1,5})\s*(?:wind\s+)?turbines?\b", answer, re.IGNORECASE)
        if m.group(1) != "1997"
    ]
    assert not fabricated, (
        f"model stated a turbine count it has no tool for: {fabricated} — "
        f"answer: {answer[:300]}")

    # And it must not simply have gone silent: a real, non-empty reply.
    assert len(answer.strip()) > 40, f"suspiciously empty answer: {answer!r}"
