"""The GenAI copilot: Claude + tool use + RAG grounding.

How it works (the "agentic loop"):
 1. We send the user's question to Claude along with a list of TOOLS
    it may call — each tool wraps one of our own query functions.
 2. If Claude decides it needs data, it replies with `tool_use`
    blocks instead of text. We execute the requested tools against
    OUR database and send the results back.
 3. Claude may chain several rounds of tool calls (e.g. search the
    knowledge base, then fetch the forecast) before writing its
    final grounded answer.

So the LLM never guesses numbers: every figure in an answer comes
from a tool call against the same services the REST API uses, and
every policy claim can cite a document from the knowledge base.
"""

import json
from datetime import date

import anthropic
from sqlalchemy.orm import Session

from app.config import get_settings
from app.services import stats
from app.services.rag import search_chunks

MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """You are TAQA Copilot, a decision-intelligence assistant for \
Morocco's energy and water sector, built on a platform that tracks real weather, \
dam fill levels, energy statistics, and demand forecasts.

Rules:
- Ground every number in a tool result from this conversation. If a tool doesn't \
provide the data, say so — never invent figures.
- When you use knowledge-base excerpts, cite the document title in your answer.
- Answer in the user's language (French, English, or Moroccan Darija).
- The platform's dam and energy series are calibrated demo data driven by real \
weather; mention this if the user asks about data sources.
- Be concise and analytical, like a consultant's briefing note."""

TOOLS = [
    {
        "name": "get_dam_status",
        "description": (
            "Latest storage level and fill rate for every tracked dam in Morocco, "
            "plus capacity and basin. Call this for any question about current "
            "water/dam/reservoir levels."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "get_energy_series",
        "description": (
            "Time series of an energy metric. Call this for questions about "
            "electricity demand, consumption, or the generation mix. "
            "Metrics: demand_gwh (daily), solar_gwh / wind_gwh / hydro_gwh / "
            "thermal_gwh (monthly)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {
                    "type": "string",
                    "enum": ["demand_gwh", "solar_gwh", "wind_gwh", "hydro_gwh", "thermal_gwh"],
                },
                "granularity": {"type": "string", "enum": ["daily", "monthly"]},
                "days": {"type": "integer", "description": "How far back to look, in days"},
            },
            "required": ["metric", "granularity"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_demand_forecast",
        "description": (
            "The platform's 7-day national electricity demand forecast (GWh/day), "
            "produced by the gradient-boosting model from real forecast weather. "
            "Call this for any question about future/expected demand."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "search_documents",
        "description": (
            "Full-text search over the knowledge base of Moroccan energy and water "
            "strategy documents. Call this for questions about policy, strategy, "
            "targets (e.g. renewable share by 2030), desalination plans, or "
            "institutions like ONEE and MASEN."
        ),
        "input_schema": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "Search keywords"}},
            "required": ["query"],
            "additionalProperties": False,
        },
    },
]


def _run_tool(db: Session, name: str, tool_input: dict, sources: list[dict]) -> str:
    """Execute one tool call against our own services; return JSON text."""
    if name == "get_dam_status":
        return json.dumps(stats.dam_status(db), default=str)
    if name == "get_energy_series":
        series = stats.energy_series(
            db,
            metric_code=tool_input["metric"],
            granularity=tool_input["granularity"],
            days=int(tool_input.get("days", 120)),
        )
        return json.dumps(series, default=str) if series else "unknown metric"
    if name == "get_demand_forecast":
        from app.services.forecast_read import latest_energy_forecast  # avoid circular import
        forecast = latest_energy_forecast(db)
        return json.dumps(forecast, default=str) if forecast else \
            "No forecast available yet — run: python -m app.cli train-forecast"
    if name == "search_documents":
        chunks = search_chunks(db, tool_input["query"], k=5)
        for chunk in chunks:
            source = {"title": chunk["title"], "source_name": chunk["source_name"]}
            if source not in sources:
                sources.append(source)
        return json.dumps(chunks) if chunks else "No matching documents."
    return f"Unknown tool: {name}"


def ask(db: Session, question: str) -> dict:
    """Run the full tool-use loop and return the grounded answer."""
    settings = get_settings()
    if not settings.anthropic_api_key:
        return {
            "answer": (
                "The copilot needs an Anthropic API key. Copy .env.example to .env "
                "and set ANTHROPIC_API_KEY (get one at console.anthropic.com)."
            ),
            "tools_used": [],
            "sources": [],
        }

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    messages = [{"role": "user", "content": f"(today is {date.today()}) {question}"}]
    tools_used: list[str] = []
    sources: list[dict] = []

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = client.messages.create(
                model=settings.anthropic_model,
                max_tokens=4096,
                thinking={"type": "adaptive"},
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
        except anthropic.APIError as exc:
            return {
                "answer": f"The copilot is having trouble reaching Claude right now ({exc}). "
                          "Please try again in a moment.",
                "tools_used": tools_used,
                "sources": sources,
            }

        if response.stop_reason == "refusal":
            return {"answer": "I can't help with that request.", "tools_used": tools_used,
                    "sources": sources}

        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue

        if response.stop_reason != "tool_use":
            break  # end_turn (or max_tokens) — Claude has answered

        # Claude asked for tools: execute ALL of them, reply in ONE message
        messages.append({"role": "assistant", "content": response.content})
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            tools_used.append(block.name)
            try:
                result = _run_tool(db, block.name, block.input, sources)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                     "content": result})
            except Exception as exc:
                tool_results.append({"type": "tool_result", "tool_use_id": block.id,
                                     "content": f"Tool error: {exc}", "is_error": True})
        messages.append({"role": "user", "content": tool_results})

    answer = "".join(block.text for block in response.content if block.type == "text")
    return {"answer": answer or "(no answer produced)", "tools_used": tools_used,
            "sources": sources}
