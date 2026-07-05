"""Database engine and session management (SQLAlchemy 2.0, sync).

We use the synchronous driver on purpose: it is simpler to read and
debug, and at this project's scale the async variant buys nothing.
FastAPI runs sync endpoints in a thread pool, so the server still
handles concurrent requests fine.
"""

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings

# pool_pre_ping: check a connection is alive before using it, so the
# API survives database restarts without stale-connection errors.
engine = create_engine(get_settings().database_url, pool_pre_ping=True)

SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency: one database session per request.

    `yield` hands the session to the endpoint; the `finally` block
    guarantees it is closed even if the endpoint raises.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
