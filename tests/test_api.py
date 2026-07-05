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
    assert response.json() == {"status": "ok"}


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
