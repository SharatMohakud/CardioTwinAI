"""Database engine and session helpers."""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session

from config.settings import get_settings


@lru_cache
def get_engine() -> Engine:
    """Engine for DATABASE_URL (one per process). It connects on first use."""
    return create_engine(get_settings().database_url, pool_pre_ping=True)


@contextmanager
def session_scope(engine: Engine | None = None) -> Iterator[Session]:
    """One transaction: commits on success, rolls back completely on any error."""
    with Session(engine or get_engine()) as session, session.begin():
        yield session
