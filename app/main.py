"""TAQA Copilot — application entrypoint.

Run locally:
    .venv/bin/uvicorn app.main:app --reload

Interactive API docs (generated automatically by FastAPI from the
routers and Pydantic schemas): http://localhost:8000/docs
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.routers import copilot, core, forecasts

app = FastAPI(
    title="TAQA Copilot",
    description=(
        "AI decision-intelligence platform for Morocco's energy & water sector: "
        "real weather ingestion, demand forecasting, and a citation-grounded "
        "GenAI copilot."
    ),
    version="0.1.0",
)

app.include_router(core.router, prefix="/api")
app.include_router(forecasts.router, prefix="/api")
app.include_router(copilot.router, prefix="/api")

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
