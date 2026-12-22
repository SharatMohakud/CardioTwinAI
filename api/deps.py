"""Dependencies: database session per request and the API key check."""
from __future__ import annotations

import secrets
from collections.abc import Iterator

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.orm import Session

from config.settings import get_settings
from database.session import session_scope

API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False, description="API_KEY from .env")
PLACEHOLDER_KEYS = {"", "change_me"}


def get_session(request: Request) -> Iterator[Session]:
    """One transaction per request: committed on success, rolled back on any error."""
    with session_scope(request.app.state.engine) as session:
        yield session


def require_api_key(key: str | None = Security(API_KEY_HEADER)) -> None:
    expected = get_settings().api_key
    if expected in PLACEHOLDER_KEYS:
        raise HTTPException(503, "API_KEY is not set in .env, so every request is refused.")
    # compare_digest takes the same time however many characters match.
    if key is None or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key header.", headers={"WWW-Authenticate": "APIKey"})


SessionDep = Depends(get_session)
