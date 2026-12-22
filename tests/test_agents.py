"""Phase 7 tests: routing, agents, aggregator, monitoring rules and the agent tables.

SYNTHETIC rows on in-memory SQLite, a small synthetic risk model and a fake ECG result, so the
tests need neither the project database nor the trained models. With TEST_DATABASE_URL set to an
EMPTY throwaway PostgreSQL database they also run there, with the migration test.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime

import joblib
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from sklearn.base import clone
from sqlalchemy import create_engine, event, func, inspect, select

from agents.common import AgentResult
from agents.monitoring_agent import agent as monitoring_module
from agents.monitoring_agent.rules import CONFIG_PATH, check, load_config
from agents.routing_agent.graph import run_query
from agents.routing_agent.intents import detect, find_patient, find_scenario
from config.settings import PROJECT_ROOT, get_settings
from data_engineering import heart_disease, ptbxl
from data_engineering.features import select_features
from database.loaders import load_heart_disease, load_ptbxl
from database.models import AgentExecutionLog, Base, HealthMonitoringEvent, SimulationRun
from database.session import session_scope
from digital_twin import state as twin_state
from digital_twin.state import Parameter
from models.cardiac_risk import predict as risk_predict
from models.cardiac_risk import train
from tests.synthetic import clinical_table, write_heart_disease, write_ptbxl

POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_URL, reason="TEST_DATABASE_URL is not set")
SOURCES = {"measured", "predicted", "simulated", "imputed", "unavailable"}

RISK = "Analyze the cardiac risk of patient cleveland-0001"
ECG = "Analyze this patient's ECG"
WHAT_IF = "What happens if cleveland-0001's systolic blood pressure changes to 130?"
TRENDS = "Show the health trends for cleveland-0001"
MULTI = "Give me the ECG and the health trends for patient 100"


@pytest.fixture(scope="module")
def synthetic_bundle():
    features, target = select_features(clinical_table(), "main_no_flag")
    pipeline = train.make_pipeline("main_no_flag", clone(train.MODELS["logistic_regression"][0])).fit(features, target)
    background = pipeline.named_steps["preprocess"].transform(features).astype(float).mean()
    card = {"model_name": "synthetic", "model_version": "0", "threshold": 0.5, "features": list(features.columns)}
    return {"pipeline": pipeline, "background": background, "card": card}


@pytest.fixture(autouse=True)
def offline_models(monkeypatch, synthetic_bundle):
    """Synthetic risk model, fake ECG analysis and no ECG cache: no real files are used."""
    monkeypatch.setattr(risk_predict, "load_model", lambda path=None: synthetic_bundle)
    monkeypatch.setattr(twin_state, "load_model", lambda path=None: synthetic_bundle)
    monkeypatch.setattr(monitoring_module, "_ecg_cache", lambda path=None: None)
    from models.ecg import predict as ecg_predict

    def fake_analyze(record):
        return ecg_predict.ECGResult(
            record=str(record), probabilities={"NORM": 0.8, "MI": 0.1, "STTC": 0.1, "CD": 0.05, "HYP": 0.02},
            predicted_classes=["NORM"], heart_rate_bpm=72.0,
            hrv=ecg_predict.HeartRateVariability(beats=12, mean_rr_ms=833.0, sdnn_ms=30.0, rmssd_ms=25.0),
            quality=ecg_predict.SignalQuality(status="ok", issues=[]), model_name="fake_ecg", model_version="0",
        )

    monkeypatch.setattr(ecg_predict, "analyze_ecg", fake_analyze)


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=needs_postgres)])
def engine(request, tmp_path):
    if request.param == "sqlite":
        engine = create_engine("sqlite://")
        event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    else:
        engine = create_engine(POSTGRES_URL)
        assert not inspect(engine).get_table_names(), "TEST_DATABASE_URL must be an empty database"
    Base.metadata.create_all(engine)
    with session_scope(engine) as session:
        load_heart_disease(session, heart_disease.build(write_heart_disease(tmp_path / "h"))[0], is_synthetic=True)
        load_ptbxl(session, ptbxl.build(write_ptbxl(tmp_path / "e"))[0], is_synthetic=True)
    yield engine
    Base.metadata.drop_all(engine)
    engine.dispose()


def steps(response) -> list[str]:
    return [step["step"] for step in response["trace"]]


def count(engine, model) -> int:
    with session_scope(engine) as session:
        return session.scalar(select(func.count()).select_from(model))


# --- intent rules ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "patient", "intents"),
    [
        (RISK, None, ["risk_agent"]),
        (ECG, "9898", ["ecg_agent"]),
        (WHAT_IF, None, ["digital_twin_agent", "risk_agent"]),
        (TRENDS, None, ["monitoring_agent"]),
        (MULTI, None, ["ecg_agent", "monitoring_agent"]),
        ("Full report for hungary-0042", None, ["risk_agent", "ecg_agent", "monitoring_agent"]),
        ("Is the EKG of patient 12 abnormal?", None, ["ecg_agent", "monitoring_agent"]),
        ("Hello there", None, []),
        ("What happens next for cleveland-0001?", None, []),  # no value to change: not a what-if
    ],
)
def test_intents(query, patient, intents) -> None:
    assert detect(query, patient).intents == intents


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("cleveland-0001", "cleveland-0001"), ("Cleveland 7", "cleveland-0007"), ("VA-Long-Beach-12", "va_long_beach-0012"),
        ("patient 9898", "9898"), ("PTB-XL patient #15709", "15709"), ("this patient", None),
    ],
)
def test_patient_ids(text, expected) -> None:
    assert find_patient(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (WHAT_IF, {"systolic_bp": 130.0}),
        ("what if cholesterol 200", {"cholesterol": 200.0}),
        ("if the diastolic blood pressure were 85", {"diastolic_bp": 85.0}),
        ("blood pressure from 145 to 120 and max heart rate to 160", {"systolic_bp": 120.0, "max_heart_rate": 160.0}),
        ("if her ST depression drops to 0.5", {"st_depression": 0.5}),
    ],
)
def test_scenario_values(text, expected) -> None:
    assert find_scenario(text) == expected


def test_an_llm_setting_still_uses_the_rules(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    get_settings.cache_clear()
    try:
        from agents.routing_agent.intents import understand

        found = understand(RISK)
        assert found.intents == ["risk_agent"] and found.classifier == "rules"
        assert "no LLM classifier exists" in found.notes[-1]
    finally:
        get_settings.cache_clear()


# --- graph routes ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "patient", "agents"),
    [
        (RISK, None, ["risk_agent"]),
        (ECG, "100", ["ecg_agent"]),
        (WHAT_IF, None, ["digital_twin_agent", "risk_agent"]),
        (TRENDS, None, ["monitoring_agent"]),
        (MULTI, None, ["ecg_agent", "monitoring_agent"]),
    ],
)
def test_each_question_runs_exactly_the_expected_agents(engine, query, patient, agents) -> None:
    response = run_query(query, patient, engine=engine)
    assert steps(response) == ["understand", *agents, "aggregate"]
    assert [s["agent"] for s in response["sections"]] == agents
    assert response["status"] == "ok" and response["errors"] == []
    assert response["answer"].endswith(response["disclaimer"])


def test_what_if_chains_into_risk_and_saves_the_run(engine) -> None:
    response = run_query(WHAT_IF, engine=engine)
    twin, risk = response["sections"]
    labels = {item["label"]: item for item in twin["items"]}
    assert labels["systolic_bp (scenario)"]["value"] == 130 and labels["systolic_bp (scenario)"]["source"] == "simulated"
    assert labels["cardiac_risk (baseline)"]["value"] == next(
        i["value"] for i in risk["items"] if i["label"] == "cardiac_risk")
    assert twin["details"]["simulation_run_id"] is not None and count(engine, SimulationRun) == 1
    assert "What-if assumptions" in response["answer"]


def test_every_item_is_labelled_with_source_agent_and_model(engine) -> None:
    for query in (RISK, WHAT_IF, TRENDS):
        for section in run_query(query, engine=engine)["sections"]:
            for item in section["items"]:
                assert item["source"] in SOURCES and item["agent"] == section["agent"]
                assert "model" in item
    risk = run_query(RISK, engine=engine)["sections"][0]
    assert risk["model"] == "synthetic 0"
    assert {i["source"] for i in risk["items"] if i["label"] == "cardiac_risk"} == {"predicted"}


def test_unknown_question_gives_a_helpful_fallback(engine) -> None:
    response = run_query("Tell me a joke", engine=engine)
    assert response["status"] == "fallback" and steps(response) == ["understand", "fallback", "aggregate"]
    assert "I can answer questions about" in response["answer"] and "cleveland-0001" in response["answer"]


def test_unknown_patient_gives_a_clear_error(engine) -> None:
    response = run_query("Analyze the cardiac risk of patient cleveland-0999", engine=engine)
    assert response["status"] == "failed" and steps(response) == ["understand", "aggregate"]
    assert response["errors"][0]["type"] == "unknown_patient"
    assert "no patient 'cleveland-0999'" in response["answer"]


def test_question_without_a_patient(engine) -> None:
    response = run_query(ECG, engine=engine)
    assert response["errors"][0]["type"] == "no_patient" and "Name a patient" in response["answer"]


def test_patient_type_mismatches_are_explained(engine) -> None:
    ecg_for_uci = run_query("Analyze the ECG of cleveland-0001", engine=engine)["sections"][0]
    assert ecg_for_uci["status"] == "not_applicable" and "stores no ECG signal" in ecg_for_uci["summary"]
    risk_for_ptbxl = run_query("What is the cardiac risk of patient 100?", engine=engine)["sections"][0]
    assert risk_for_ptbxl["status"] == "not_applicable" and "does not record" in risk_for_ptbxl["summary"]


def test_a_failing_agent_still_gives_an_aggregated_answer(engine) -> None:
    def broken(session, state):
        raise RuntimeError("risk service exploded")

    response = run_query("Risk and health trends for cleveland-0001", engine=engine, agents={"risk_agent": broken})
    assert steps(response) == ["understand", "risk_agent", "monitoring_agent", "aggregate"]
    assert response["status"] == "partial"
    assert response["errors"] == [{"agent": "risk_agent", "type": "RuntimeError", "message": "risk service exploded"}]
    assert [s["agent"] for s in response["sections"]] == ["monitoring_agent"]
    assert "Problems:" in response["answer"] and "risk service exploded" in response["answer"]


def test_invalid_agent_output_is_an_error_not_an_answer(engine) -> None:
    response = run_query(RISK, engine=engine, agents={"risk_agent": lambda session, state: {"agent": "risk_agent"}})
    assert response["status"] == "failed" and response["sections"] == []
    assert response["errors"][0]["type"] == "ValidationError"


def test_every_run_writes_one_log_row(engine) -> None:
    queries = [RISK, WHAT_IF, TRENDS, "Tell me a joke", "risk of cleveland-0999"]
    responses = [run_query(query, engine=engine) for query in queries]
    assert count(engine, AgentExecutionLog) == len(queries)
    with session_scope(engine) as session:
        for response in responses:
            log = session.scalar(select(AgentExecutionLog).where(AgentExecutionLog.run_id == response["run_id"]))
            assert log.status == response["status"] and log.classifier == "rules"
            assert [step["step"] for step in log.trace] == steps(response)
            assert log.duration_ms is not None


def test_monitoring_events_are_saved_with_their_run(engine) -> None:
    response = run_query(TRENDS, engine=engine)
    events = response["sections"][0]["details"]["events"]
    with session_scope(engine) as session:
        log = session.scalar(select(AgentExecutionLog).where(AgentExecutionLog.run_id == response["run_id"]))
        saved = session.scalars(select(HealthMonitoringEvent).where(HealthMonitoringEvent.agent_log_id == log.id)).all()
        assert len(saved) == len(events) > 0
        assert {row.event_type for row in saved} == {event["event_type"] for event in events}


# --- monitoring rules ------------------------------------------------------------------------------


NOW = datetime(2026, 12, 22, tzinfo=UTC)


def measured(value, timestamp=None) -> Parameter:
    return Parameter(value=value, unit=None, source="measured", source_dataset="synthetic", timestamp=timestamp)


def threshold(parameter: str, value):
    events = [e for e in check({parameter: measured(value)}, [], NOW) if e.event_type == "threshold"]
    return events[0].severity if events else None


@pytest.mark.parametrize(
    ("parameter", "value", "severity"),
    [
        ("systolic_bp", 129, None), ("systolic_bp", 130, "info"), ("systolic_bp", 139, "info"),
        ("systolic_bp", 140, "warning"), ("systolic_bp", 180, "warning"), ("systolic_bp", 181, "critical"),
        ("heart_rate", 49, "warning"), ("heart_rate", 50, None), ("heart_rate", 100, None), ("heart_rate", 101, "warning"),
        ("cholesterol", 199, None), ("cholesterol", 200, "info"), ("cholesterol", 239, "info"),
        ("cholesterol", 240, "warning"), ("spo2", 93, "warning"), ("spo2", 94, None),
        ("fasting_blood_sugar_high", True, "info"), ("fasting_blood_sugar_high", False, None),
        ("ecg_quality", "poor: baseline_jump", "warning"), ("ecg_quality", "ok", None),
    ],
)
def test_thresholds_on_boundary_values(parameter, value, severity) -> None:
    assert threshold(parameter, value) == severity


def test_imputed_values_are_not_judged() -> None:
    imputed = Parameter(value=200, unit="mmHg", source="imputed", source_dataset=None, timestamp=None)
    events = check({"systolic_bp": imputed}, [], NOW)
    assert not [e for e in events if e.event_type == "threshold"]
    assert [e for e in events if e.event_type == "missing"][0].message.endswith("systolic_bp")


def test_trend_and_change_from_baseline() -> None:
    rising = check({}, [(None, {"systolic_bp": 120}), (None, {"systolic_bp": 150})], NOW)
    assert [(e.event_type, e.value) for e in rising if e.event_type in ("trend", "change_from_baseline")] == [
        ("trend", "rising"), ("change_from_baseline", 30.0)]
    stable = check({}, [(None, {"systolic_bp": 120}), (None, {"systolic_bp": 124})], NOW)
    assert [e.value for e in stable if e.event_type == "trend"] == ["stable"]
    assert not [e for e in stable if e.event_type == "change_from_baseline"]
    single = check({}, [(None, {"systolic_bp": 120})], NOW)
    assert [e.event_type for e in single] == ["insufficient_history", "undated"]


def test_dates_and_unavailable_values() -> None:
    old = check({"heart_rate": measured(70, datetime(1994, 9, 1))}, [], NOW)
    assert "outdated" in {e.event_type for e in old}
    recent = check({"heart_rate": measured(70, datetime(2026, 12, 1))}, [], NOW)
    assert "outdated" not in {e.event_type for e in recent}
    gone = Parameter(value=None, unit="%", source="unavailable", source_dataset=None, timestamp=None)
    events = check({"spo2": gone}, [], NOW)
    assert [e.message for e in events if e.event_type == "unavailable"] == [
        "Not recorded for this patient, so not checked: spo2"]


def test_hrv_values_get_one_caveat() -> None:
    events = check({"hrv_sdnn": measured(40), "hrv_rmssd": measured(30)}, [], NOW)
    caveats = [e for e in events if e.event_type == "caveat"]
    assert len(caveats) == 1 and caveats[0].parameter == "hrv_sdnn, hrv_rmssd"


def test_config_is_labelled_and_cites_sources() -> None:
    config = load_config()
    assert config["label"] == "Configurable, educational, not clinical advice"
    text = CONFIG_PATH.read_text(encoding="utf-8")
    for source in ("ACC/AHA 2017", "Kusumoto", "Page et al.", "NCEP", "BTS", "ESC and NASPE"):
        assert source in text


def test_ptbxl_monitoring_uses_the_ecg_cache(engine, monkeypatch) -> None:
    cache = pd.DataFrame({"heart_rate": [60.0, 95.0], "sdnn_ms": [30.0, 40.0], "rmssd_ms": [20.0, 30.0],
                          "quality_issues": [None, "baseline_jump"]}, index=pd.Index([1, 2], name="ecg_id"))
    monkeypatch.setattr(monitoring_module, "_ecg_cache", lambda path=None: cache)
    section = run_query("Show the health trends for patient 100", engine=engine)["sections"][0]
    found = {(e["event_type"], e["parameter"]): e for e in section["details"]["events"]}
    assert found[("trend", "heart_rate")]["value"] == "rising"
    assert found[("change_from_baseline", "heart_rate")]["value"] == 35.0
    assert found[("threshold", "ecg_quality")]["severity"] == "warning"


def test_agent_result_format_rejects_unknown_sources() -> None:
    with pytest.raises(ValueError):
        AgentResult(agent="risk_agent", status="ok", summary="x",
                    items=[{"label": "a", "value": 1, "source": "guessed"}])


# --- migration -------------------------------------------------------------------------------------


@needs_postgres
def test_migration_0003_upgrades_and_downgrades_cleanly(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
    get_settings.cache_clear()
    config = Config(PROJECT_ROOT / "alembic.ini")
    engine = create_engine(POSTGRES_URL)
    new = {"agent_execution_logs", "health_monitoring_events"}
    try:
        assert not inspect(engine).get_table_names(), "TEST_DATABASE_URL must be an empty database"
        command.upgrade(config, "head")
        command.check(config)
        command.downgrade(config, "0003")  # later migrations add their own tables
        before = set(inspect(engine).get_table_names())
        assert new <= before
        command.downgrade(config, "0002")
        assert set(inspect(engine).get_table_names()) == before - new
        command.upgrade(config, "head")
        command.downgrade(config, "base")
        assert inspect(engine).get_table_names() == ["alembic_version"]
    finally:
        with engine.begin() as connection:
            for table in [*inspect(engine).get_table_names()]:
                connection.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
        engine.dispose()
        get_settings.cache_clear()
