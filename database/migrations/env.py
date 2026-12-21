"""Alembic environment. The database URL comes from DATABASE_URL / .env, never alembic.ini."""
from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine

from config.settings import get_settings
from database.models import Base

target_metadata = Base.metadata


def run_offline() -> None:
    """Print the SQL instead of running it (alembic upgrade head --sql)."""
    context.configure(
        url=get_settings().database_url, target_metadata=target_metadata, literal_binds=True
    )
    with context.begin_transaction():
        context.run_migrations()


def run_online() -> None:
    engine = create_engine(get_settings().database_url)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_offline()
else:
    run_online()
