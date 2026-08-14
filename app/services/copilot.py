"""The GenAI copilot: an LLM + tool use + RAG grounding.

How it works (the "agentic loop"):
 1. We send the user's question to the model along with a list of
    TOOLS it may call — each tool wraps one of our own query functions.
 2. If the model decides it needs data, it replies with a tool call
    instead of text. We execute the requested tools against OUR
    database and send the results back.
 3. The model may chain several rounds of tool calls (e.g. search the
    knowledge base, then fetch the forecast) before writing its
    final grounded answer.

So the LLM never guesses numbers: every figure in an answer comes
from a tool call against the same services the REST API uses, and
every policy claim can cite a document from the knowledge base.

Two providers implement that same loop — Gemini (default, free tier)
and Claude — selected by LLM_PROVIDER. The loop's *shape* is identical
in both; only the message format differs, because each vendor spells
tool calls differently. Everything that matters conceptually — the
tool schemas, `_run_tool`, the grounding rules, the citation tracking —
is shared, so switching providers changes plumbing, not behaviour.
"""

import json
import time
from datetime import date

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
        # Clamp to the same bounds the HTTP endpoint enforces via
        # Query(ge=1, le=2000). Tool arguments are model-generated, so this
        # is an untrusted boundary just like a request parameter — and
        # without the clamp an absurd value raises OverflowError inside
        # timedelta rather than returning data.
        try:
            days = int(tool_input.get("days", 120))
        except (TypeError, ValueError):
            days = 120
        days = max(1, min(days, 2000))
        series = stats.energy_series(
            db,
            metric_code=tool_input["metric"],
            granularity=tool_input["granularity"],
            days=days,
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


def _no_key(service: str, variable: str, url: str) -> dict:
    """The response when the selected provider has no key configured."""
    return {
        "answer": (
            f"The copilot needs a {service} API key. Copy .env.example to .env "
            f"and set {variable} (get one at {url})."
        ),
        "tools_used": [],
        "sources": [],
    }


def ask(db: Session, question: str) -> dict:
    """Run the tool-use loop on the configured provider."""
    settings = get_settings()
    if settings.llm_provider == "claude":
        return _ask_claude(db, question, settings)
    return _ask_gemini(db, question, settings)


#: Transient capacity failures — worth waiting out on the same model.
#: Gemini's free tier returns 503 "high demand" sporadically; a live demo
#: that dies on one unlucky call is the failure mode this guards against.
_RETRY_CODES = {500, 502, 503, 504}
#: Quota exhaustion. Retrying the SAME model is futile — free-tier quotas
#: are per-model-per-day (gemini-3.7-flash allows 20 requests), so the only
#: useful response is to move to a different model.
_QUOTA_CODE = 429
#: Retired / unavailable model. Also worth moving on rather than failing:
#: Google retires models, and it surfaces at call time, not at startup.
_MOVE_ON_CODES = {404, _QUOTA_CODE}
_RETRY_ATTEMPTS = 3
_RETRY_BACKOFF = 1.5  # seconds, doubled each attempt


def _generate_with_retry(client, settings, contents, config):
    """One model call, with transient retries and cross-model failover.

    Two different failures, two different responses:
      * 5xx capacity  -> wait and retry the same model.
      * 429 / 404     -> that model is out of quota or gone; try the next
                         model in the chain, because quotas are per-model.

    Anything else (a bad key, a malformed request) is raised immediately —
    retrying those just delays an error the caller needs to see.
    """
    from google.genai import errors

    chain = settings.gemini_model_chain
    last_error = None
    for model in chain:
        delay = _RETRY_BACKOFF
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                return client.models.generate_content(
                    model=model, contents=contents, config=config,
                )
            except errors.APIError as exc:
                code = getattr(exc, "code", None)
                last_error = exc
                if code in _MOVE_ON_CODES:
                    break            # this model is unusable; next in chain
                if code not in _RETRY_CODES or attempt == _RETRY_ATTEMPTS - 1:
                    raise            # not transient, or out of attempts
                time.sleep(delay)
                delay *= 2
    raise last_error


def _ask_gemini(db: Session, question: str, settings) -> dict:
    """Gemini tool-use loop — the default, free-tier path.

    Mirrors `_ask_claude` step for step. Two differences worth knowing:
    the tool schemas are handed over unchanged via `parameters_json_schema`
    (no conversion needed), and automatic function calling is switched OFF
    so this loop — not the SDK — decides what runs against our database.
    """
    if not settings.gemini_api_key:
        return _no_key("Gemini", "GEMINI_API_KEY", "aistudio.google.com/apikey")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=settings.gemini_api_key)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=tool["name"],
                description=tool["description"],
                parameters_json_schema=tool["input_schema"],
            )
            for tool in TOOLS
        ])],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )

    contents = [types.Content(
        role="user",
        parts=[types.Part.from_text(text=f"(today is {date.today()}) {question}")],
    )]
    tools_used: list[str] = []
    sources: list[dict] = []
    response = None

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            response = _generate_with_retry(client, settings, contents, config)
        except Exception:
            # Deliberately not echoing the SDK's message: it can carry the
            # request payload and key metadata into a user-facing string.
            return {
                "answer": "The copilot is having trouble reaching Gemini right now. "
                          "Please try again in a moment.",
                "tools_used": tools_used,
                "sources": sources,
            }

        calls = response.function_calls
        if not calls:
            break  # the model answered in text

        # Echo the model's turn back, then reply with ALL results at once.
        contents.append(response.candidates[0].content)
        parts = []
        for call in calls:
            tools_used.append(call.name)
            try:
                result = _run_tool(db, call.name, dict(call.args or {}), sources)
            except Exception as exc:
                result = f"Tool error: {exc}"
            parts.append(types.Part.from_function_response(
                name=call.name, response={"result": result},
            ))
        contents.append(types.Content(role="user", parts=parts))

    answer = (response.text or "").strip() if response else ""
    return {"answer": answer or "(no answer produced)", "tools_used": tools_used,
            "sources": sources}


def _ask_claude(db: Session, question: str, settings) -> dict:
    """Claude tool-use loop — kept selectable via LLM_PROVIDER=claude."""
    import anthropic

    if not settings.anthropic_api_key:
        return _no_key("Anthropic", "ANTHROPIC_API_KEY", "console.anthropic.com")

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    messages = [{"role": "user", "content": f"(today is {date.today()}) {question}"}]
    tools_used: list[str] = []
    sources: list[dict] = []

    for _ in range(MAX_TOOL_ROUNDS):
        try:
            # max_tokens caps thinking AND answer text together, so it needs
            # headroom well above the answer length or a long reasoning pass
            # truncates the reply mid-sentence.
            response = client.messages.create(
                model=settings.anthropic_model,
                max_tokens=16000,
                thinking={"type": "adaptive"},
                system=SYSTEM_PROMPT,
                tools=TOOLS,
                messages=messages,
            )
        except anthropic.APIError:
            return {
                "answer": "The copilot is having trouble reaching Claude right now. "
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
