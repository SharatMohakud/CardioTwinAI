"""The CardioTwin AI REST API.

Run (PowerShell):  uvicorn api.main:app --host 127.0.0.1 --port 8000
Docs:              http://127.0.0.1:8000/docs

Every endpoint except /health and the docs needs the X-API-Key header (API_KEY in .env).
"""
from __future__ import annotations

from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import Engine

from api import errors
from api.deps import require_api_key
from api.routers import general, models, patients
from config import get_settings, setup_logging
from database.session import get_engine

VERSION = "0.8.0"
STREAMLIT_ORIGINS = ["http://localhost:8501", "http://127.0.0.1:8501"]
DESCRIPTION = (
    "Research and educational prototype, **not a medical device**. Predictions are model outputs; "
    "what-if results are model-based estimates, not physiological simulations. "
    "Use the **Authorize** button with the API key from `.env`."
)


def create_app(engine: Engine | None = None, upload_dir: Path | None = None) -> FastAPI:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    app = FastAPI(title="CardioTwin AI API", version=VERSION, description=DESCRIPTION)
    app.state.engine = engine or get_engine()
    app.state.upload_dir = upload_dir or settings.data_dir / "uploads" / "ecg"

    errors.install(app)
    app.add_middleware(CORSMiddleware, allow_origins=STREAMLIT_ORIGINS, allow_methods=["GET", "POST", "PATCH"],
                       allow_headers=["X-API-Key", "Content-Type", "X-Request-ID"], expose_headers=["X-Request-ID"])

    app.include_router(general.health)
    protected = [Depends(require_api_key)]
    for router in (patients.router, models.risk, models.ecg, models.twin, models.monitoring,
                   general.agent, general.analytics):
        app.include_router(router, dependencies=protected)
    return app


app = create_app()
