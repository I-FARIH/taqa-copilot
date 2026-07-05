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

    # GenAI copilot (optional — endpoints explain themselves if unset)
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-opus-4-8"


@lru_cache
def get_settings() -> Settings:
    """Cached accessor so the .env file is parsed only once per process."""
    return Settings()
