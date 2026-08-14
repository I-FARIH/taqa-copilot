"""Application settings, loaded once from environment variables / .env.

pydantic-settings reads each field from an environment variable of the
same name (case-insensitive) and validates its type. Missing optional
fields fall back to the defaults below.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://taqa:taqa_dev_only@localhost:5432/taqa"

    # GenAI copilot (optional — endpoints explain themselves if unset).
    # Which provider drives the tool-use loop: "gemini" or "claude".
    # Gemini is the default because its free tier costs nothing to run;
    # the Claude path is kept and stays selectable via LLM_PROVIDER.
    llm_provider: str = "gemini"

    gemini_api_key: str = ""
    # Google retires models, and a retired one 404s at call time rather than
    # at startup — gemini-2.5-flash was already closed to new accounts by
    # 2026-08. `gemini-flash-latest` is the never-retiring alias if this ever
    # breaks, at the cost of behaviour drifting under you.
    gemini_model: str = "gemini-3.5-flash-lite"

    # Free-tier request quotas are PER MODEL and small — gemini-3.7-flash
    # allows only 20 requests/day, and one copilot question costs two or
    # more (decide-tool, then answer). Exhausting one model therefore does
    # not exhaust the account, so on a 429 the loop moves to the next model
    # here rather than failing. Comma-separated; leave empty to disable.
    gemini_fallback_models: str = "gemini-3.1-flash-lite,gemini-3.6-flash,gemini-flash-lite-latest"

    @property
    def gemini_model_chain(self) -> list[str]:
        """Primary model first, then each configured fallback."""
        chain = [self.gemini_model]
        chain += [m.strip() for m in self.gemini_fallback_models.split(",") if m.strip()]
        return list(dict.fromkeys(chain))  # de-duplicate, preserve order

    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-5"


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so the .env file is parsed only once per process."""
    return Settings()
