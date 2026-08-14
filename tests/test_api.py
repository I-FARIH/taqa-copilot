"""API integration tests — need the Postgres container running.

They are skipped automatically when the database is unreachable, so
`pytest` stays green in environments without Docker.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text


def _database_available() -> bool:
    try:
        from app.database import engine
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _database_available(), reason="database not running")


@pytest.fixture(scope="module")
def client():
    from app.main import app
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_regions_seeded(client):
    regions = client.get("/api/regions").json()
    assert len(regions) == 12
    assert any(r["name"] == "Casablanca-Settat" for r in regions)


def test_dam_status_shape(client):
    dams = client.get("/api/dams/status").json()
    assert len(dams) >= 3
    for dam in dams:
        assert 0 <= (dam["fill_rate_pct"] or 0) <= 110


def test_unknown_metric_404(client):
    assert client.get("/api/energy/nonsense_metric").status_code == 404


def test_unknown_dam_404(client):
    assert client.get("/api/dams/9999/history").status_code == 404


def test_copilot_validates_input(client):
    # question too short → FastAPI/Pydantic rejects it before any LLM call
    response = client.post("/api/copilot/ask", json={"question": "hi"})
    assert response.status_code == 422


def test_documents_listed(client):
    documents = client.get("/api/copilot/documents").json()
    assert len(documents) >= 3
    assert all(d["chunks"] > 0 for d in documents)


def test_models_scoreboard_shape(client):
    versions = client.get("/api/forecasts/models").json()
    assert len(versions) >= 2
    for version in versions:
        assert version.keys() >= {"id", "name", "algorithm", "trained_at", "metrics"}


def test_models_scoreboard_has_baseline_and_gbm(client):
    # dashboard's "Model accuracy" tile matches on these exact algorithm
    # strings and reads mape_pct off each — a rename here silently
    # breaks the tile without failing anything else.
    versions = client.get("/api/forecasts/models").json()
    baseline = next(v for v in versions
                     if v["algorithm"] == "seasonal_naive_lag7" and "mape_pct" in v["metrics"])
    gbm = next(v for v in versions
               if v["algorithm"] == "hist_gradient_boosting" and "mape_pct" in v["metrics"])
    assert baseline["metrics"]["mape_pct"] > 0
    assert gbm["metrics"]["mape_pct"] > 0


def test_gbm_reports_improvement_over_seasonal_baseline(client):
    # the golden rule this project is built on: the trained model must
    # beat the dumb baseline, and must say by how much.
    versions = client.get("/api/forecasts/models").json()
    baseline = next(v for v in versions
                     if v["algorithm"] == "seasonal_naive_lag7" and "mape_pct" in v["metrics"])
    gbm = next(v for v in versions
               if v["algorithm"] == "hist_gradient_boosting" and "mape_pct" in v["metrics"])
    assert "improvement_vs_baseline_pct" in gbm["metrics"]
    assert gbm["metrics"]["mape_pct"] < baseline["metrics"]["mape_pct"]
    assert gbm["metrics"]["improvement_vs_baseline_pct"] > 0
