"""Health check, agent questions, agent history and the dashboard summary."""
from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from agents.routing_agent.graph import run_query
from api import services
from api.deps import SessionDep
from api.schemas.results import AgentLogOut, AgentQuery
from models.cardiac_risk.predict import MODEL_PATH
from models.ecg.train import ARTIFACT_DIR, WEIGHTS_FILE

health = APIRouter(tags=["health"])
agent = APIRouter(prefix="/agent", tags=["agent"])
analytics = APIRouter(prefix="/analytics", tags=["analytics"])


@health.get("/health", summary="Is the API up and can it reach the database? (no key needed)")
def get_health(request: Request) -> dict:
    try:
        with request.app.state.engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        database = "ok"
    except Exception as exc:  # report, do not raise: the health check itself must answer
        database = f"unreachable ({type(exc).__name__})"
    return {
        "status": "ok" if database == "ok" else "degraded",
        "database": database,
        "models": {"cardiac_risk": MODEL_PATH.exists(), "ecg": (ARTIFACT_DIR / WEIGHTS_FILE).exists()},
        "version": request.app.version,
        "disclaimer": "Research and educational prototype. Not a medical device.",
    }


@agent.post("/query", summary="Ask the agents a question; returns the aggregated answer and the trace")
def ask(request: AgentQuery, http: Request) -> dict:
    return run_query(request.query, request.patient_id, request.dataset, engine=http.app.state.engine)


@agent.get("/history", response_model=list[AgentLogOut], summary="Recent agent runs, newest first")
def history(limit: int = Query(20, ge=1, le=200), patient_id: str | None = None,
            session: Session = SessionDep) -> list[AgentLogOut]:
    patient = services.get_patient(session, patient_id) if patient_id else None
    return [AgentLogOut.model_validate(log, from_attributes=True) for log in services.agent_logs(session, limit, patient)]


@analytics.get("/summary", summary="Counts, class balance, model metrics and recent activity")
def summary(session: Session = SessionDep) -> dict:
    return services.analytics(session)


@analytics.get("/models", summary="Model cards and stored test metrics of the risk and ECG models")
def models() -> dict:
    return services.model_evaluation()


@analytics.get("/figures/{name}", summary="An evaluation figure (PNG) written by the evaluation scripts",
               response_class=FileResponse)
def figure(name: str) -> FileResponse:
    return FileResponse(services.figure_path(name), media_type="image/png")
