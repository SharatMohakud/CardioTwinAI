"""The routing graph: question → rule-based intents → specialist agents → one aggregated answer.

    from agents.routing_agent.graph import run_query
    response = run_query("What is the cardiac risk of patient cleveland-0001?")
    print(response["answer"])

Every node catches its own errors and records them, so the graph always reaches the aggregator.
Every run is written to agent_execution_logs (one row per question).
"""
from __future__ import annotations

import logging
import operator
import os
import time
import uuid
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Annotated, Any, TypedDict

# LangSmith tracing would send data to an outside service; it stays off unless set on purpose.
os.environ.setdefault("LANGSMITH_TRACING", "false")

from langgraph.graph import END, START, StateGraph  # noqa: E402
from sqlalchemy import Engine  # noqa: E402

from agents.common import AgentResult  # noqa: E402
from agents.monitoring_agent.agent import monitoring_agent  # noqa: E402
from agents.response_aggregator.aggregator import aggregate, fallback_text  # noqa: E402
from agents.routing_agent.intents import understand  # noqa: E402
from agents.specialists import digital_twin_agent, ecg_agent, risk_agent  # noqa: E402
from database.models import AgentExecutionLog  # noqa: E402
from database.session import get_engine, session_scope  # noqa: E402
from digital_twin.state import TwinError, _find_patient  # noqa: E402

logger = logging.getLogger("cardiotwin.agents")

AgentFunction = Callable[..., AgentResult]


class GraphState(TypedDict, total=False):
    run_id: str
    query: str
    patient_id: str | None
    dataset: str | None
    dataset_name: str | None
    database_patient_id: int | None
    intents: list[str]
    scenario: dict[str, float]
    classifier: str
    notes: list[str]
    pending: list[str]
    log_id: int | None
    fatal: bool
    agent_results: Annotated[list[dict], operator.add]
    errors: Annotated[list[dict], operator.add]
    trace: Annotated[list[dict], operator.add]
    response: dict


def _step(name: str, started: float, status: str, detail: str | None = None) -> dict:
    return {"step": name, "status": status, "ms": round((time.perf_counter() - started) * 1000, 1),
            **({"detail": detail} if detail else {})}


def default_agents() -> dict[str, AgentFunction]:
    def twin(session, state):
        return digital_twin_agent(session, state["patient_id"], state.get("scenario"), state.get("dataset"))

    return {
        "digital_twin_agent": twin,
        "risk_agent": lambda session, state: risk_agent(session, state["patient_id"], state.get("dataset")),
        "ecg_agent": lambda session, state: ecg_agent(session, state["patient_id"], state.get("dataset")),
        "monitoring_agent": lambda session, state: monitoring_agent(
            session, state["patient_id"], state.get("dataset"), agent_log_id=state.get("log_id")),
    }


def build_graph(engine: Engine | None = None, agents: Mapping[str, AgentFunction] | None = None):
    agents = {**default_agents(), **(agents or {})}  # tests may replace single agents

    def understand_node(state: GraphState) -> dict:
        started = time.perf_counter()
        found = understand(state["query"], state.get("patient_id"))
        update: dict[str, Any] = {"intents": found.intents, "scenario": found.scenario, "pending": list(found.intents),
                                  "classifier": found.classifier, "notes": found.notes,
                                  "patient_id": found.patient_id}
        errors = []
        if found.intents and not found.patient_id:
            errors.append({"agent": "routing_agent", "type": "no_patient",
                           "message": "Name a patient, e.g. cleveland-0001 (UCI) or patient 9898 (PTB-XL)."})
        elif found.patient_id:
            try:
                with session_scope(engine) as session:
                    patient = _find_patient(session, found.patient_id, state.get("dataset"))
                    update.update(dataset=patient.dataset.key, dataset_name=patient.dataset.name,
                                  database_patient_id=patient.id)
            except TwinError as exc:
                errors.append({"agent": "routing_agent", "type": "unknown_patient", "message": (
                    f"{exc}. Use the dataset's own id: cleveland-0001 to cleveland-0303, hungary-0001 to "
                    "hungary-0294, switzerland-0001 to switzerland-0123, va_long_beach-0001 to "
                    "va_long_beach-0200 (UCI), or a PTB-XL patient number such as 9898.")})
            except Exception as exc:  # database down etc.: recorded, not raised
                errors.append({"agent": "routing_agent", "type": type(exc).__name__, "message": str(exc)})
        if errors:
            update.update(errors=errors, fatal=True, pending=[])
        update["trace"] = [_step("understand", started, "error" if errors else "ok",
                                 f"intents={found.intents} patient={found.patient_id} scenario={found.scenario}")]
        return update

    def agent_node(name: str):
        def run(state: GraphState) -> dict:
            started = time.perf_counter()
            pending = [agent for agent in state.get("pending", []) if agent != name]
            try:
                with session_scope(engine) as session:
                    result = agents[name](session, state)
                result = AgentResult.model_validate(result)
            except Exception as exc:  # each agent's failure is recorded; the others still run
                logger.warning("%s failed: %s", name, exc)
                return {"pending": pending, "errors": [{"agent": name, "type": type(exc).__name__,
                                                        "message": str(exc)}],
                        "trace": [_step(name, started, "error", str(exc)[:200])]}
            return {"pending": pending, "agent_results": [result.model_dump(mode="json")],
                    "trace": [_step(name, started, result.status)]}
        return run

    def fallback_node(state: GraphState) -> dict:
        return {"notes": [*state.get("notes", []), fallback_text()], "trace": [_step("fallback", time.perf_counter(), "ok")]}

    def aggregate_node(state: GraphState) -> dict:
        started = time.perf_counter()
        response = aggregate(state)
        return {"response": response, "trace": [_step("aggregate", started, "ok")]}

    def next_step(state: GraphState) -> str:
        if state.get("fatal"):
            return "aggregate"
        if state.get("pending"):
            return state["pending"][0]
        return "aggregate" if state.get("intents") else "fallback"

    graph = StateGraph(GraphState)
    graph.add_node("understand", understand_node)
    for name in agents:
        graph.add_node(name, agent_node(name))
    graph.add_node("fallback", fallback_node)
    graph.add_node("aggregate", aggregate_node)
    graph.add_edge(START, "understand")
    targets = [*agents, "fallback", "aggregate"]
    graph.add_conditional_edges("understand", next_step, targets)
    for name in agents:
        graph.add_conditional_edges(name, next_step, targets)
    graph.add_edge("fallback", "aggregate")
    graph.add_edge("aggregate", END)
    return graph.compile()


def _status(state: GraphState) -> str:
    if not state.get("intents") and not state.get("errors"):
        return "fallback"
    if state.get("fatal"):
        return "failed"
    if state.get("errors"):
        return "partial" if state.get("agent_results") else "failed"
    return "ok"


def run_query(
    query: str,
    patient_id: str | None = None,
    dataset: str | None = None,
    engine: Engine | None = None,
    agents: Mapping[str, AgentFunction] | None = None,
) -> dict:
    """Answer one question. Writes one agent_execution_logs row and returns the structured response."""
    engine = engine or get_engine()
    run_id = str(uuid.uuid4())
    started = time.perf_counter()
    with session_scope(engine) as session:
        log = AgentExecutionLog(run_id=run_id, query=query, intents=[], agents=[], trace=[], errors=[],
                                status="running", classifier="rules")
        session.add(log)
        session.flush()
        log_id = log.id

    state: GraphState = {"run_id": run_id, "query": query, "patient_id": patient_id, "dataset": dataset,
                         "log_id": log_id, "agent_results": [], "errors": [], "trace": []}
    try:
        final = build_graph(engine, agents).invoke(state)
    except Exception as exc:  # should not happen: nodes catch their own errors
        final = {**state, "errors": [{"agent": "graph", "type": type(exc).__name__, "message": str(exc)}],
                 "fatal": True}
        final["response"] = aggregate(final)
    status = _status(final)
    response = {**final["response"], "status": status, "run_id": run_id, "trace": final.get("trace", []),
                "duration_ms": round((time.perf_counter() - started) * 1000, 1)}
    with session_scope(engine) as session:
        log = session.get(AgentExecutionLog, log_id)
        log.patient_id = final.get("database_patient_id")
        log.intents = final.get("intents", [])
        log.agents = [result["agent"] for result in final.get("agent_results", [])]
        log.trace = final.get("trace", [])
        log.errors = final.get("errors", [])
        log.status = status
        log.classifier = final.get("classifier", "rules")
        log.duration_ms = response["duration_ms"]
    response["logged_at"] = datetime.now(UTC).isoformat()
    return response
