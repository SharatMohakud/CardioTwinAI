"""Phase 6 tests: twin state, what-if simulator and storage.

They use SYNTHETIC rows and a small risk model trained on synthetic data, on in-memory SQLite.
With TEST_DATABASE_URL set to an EMPTY throwaway PostgreSQL database they also run there,
including the migration test. They never touch the project database.
"""
from __future__ import annotations

import math
import os
from datetime import datetime

import joblib
import pytest
from alembic import command
from alembic.config import Config
from sklearn.base import clone
from sqlalchemy import create_engine, event, func, inspect, select
from sqlalchemy.exc import IntegrityError

from config.settings import PROJECT_ROOT, get_settings
from data_engineering import heart_disease, ptbxl
from data_engineering.features import select_features
from database.loaders import load_heart_disease, load_ptbxl
from database.models import (
    Base,
    CardiacRiskPrediction,
    ClinicalRecord,
    Dataset,
    DigitalTwinState,
    EcgRecord,
    Patient,
    SimulationRun,
)
from database.session import session_scope
from digital_twin import simulator, state
from digital_twin.simulator import ScenarioError, sensitivity, simulate
from digital_twin.state import PARAMETERS, UCI_COLUMNS, Parameter, TwinError, build_twin
from digital_twin.storage import MeasuredDataError, save_simulation, save_twin
from models.cardiac_risk import train
from tests.synthetic import clinical_table, write_heart_disease, write_ptbxl

POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_URL, reason="TEST_DATABASE_URL is not set")
SOURCES = {"measured", "predicted", "simulated", "imputed", "unavailable"}
MEASURED_TABLES = (Dataset, Patient, ClinicalRecord, EcgRecord)


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    """A small logistic regression trained on synthetic rows, saved like the real model."""
    features, target = select_features(clinical_table(), "main_no_flag")
    pipeline = train.make_pipeline(
        "main_no_flag", clone(train.MODELS["logistic_regression"][0])
    ).fit(features, target)
    background = pipeline.named_steps["preprocess"].transform(features).astype(float).mean()
    card = {"model_name": "synthetic", "model_version": "0", "threshold": 0.5,
            "features": list(features.columns)}
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump({"pipeline": pipeline, "background": background, "card": card}, path)
    return path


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


def twin(engine, patient: str, model_path, **options):
    with session_scope(engine) as session:
        return build_twin(session, patient, model_path=model_path, use_ecg_model=False, **options)


def measured_rows(engine) -> dict[str, list[tuple]]:
    """Every measured row, in a fixed order, to compare before and after."""
    rows = {}
    with session_scope(engine) as session:
        for model in MEASURED_TABLES:
            columns = list(model.__table__.columns)
            found = session.execute(select(*columns).order_by(model.id)).all()
            rows[model.__tablename__] = [tuple(row) for row in found]
    return rows


def count(engine, model) -> int:
    with session_scope(engine) as session:
        return session.scalar(select(func.count()).select_from(model))


# --- baseline ----------------------------------------------------------------------------


def test_baseline_matches_the_latest_stored_measurement(engine, model_path) -> None:
    with session_scope(engine) as session:
        patient = session.scalar(select(Patient).where(Patient.external_id == "cleveland-0003"))
        original = patient.clinical_records[0]
        # A second, later visit of the same patient: the twin must use it.
        session.add(ClinicalRecord(
            patient_id=patient.id, site=original.site, age=62, chest_pain_type=4, resting_bp=150,
            cholesterol=240, fasting_blood_sugar_high=False, resting_ecg=0, max_heart_rate=105,
            exercise_angina=True, st_depression=2.0, st_slope=2, major_vessels=None, thal=3,
            diagnosis_num=2, has_disease=True,
        ))
    result = twin(engine, "cleveland-0003", model_path)
    with session_scope(engine) as session:
        latest = session.scalars(
            select(ClinicalRecord).join(Patient).where(Patient.external_id == "cleveland-0003")
            .order_by(ClinicalRecord.id)
        ).all()[-1]
        for name, column in UCI_COLUMNS.items():
            stored = getattr(latest, column)
            parameter = result.parameters[name]
            if stored is None:
                assert parameter.source in ("imputed", "unavailable"), name
            else:
                assert (parameter.value, parameter.source) == (stored, "measured"), name
                assert parameter.source_dataset == "heart_disease"
    assert [entry.values["age"] for entry in result.history] == [61, 62]  # oldest first
    assert result.latest_record == "cleveland-0003 record 2"
    assert result.parameters["major_vessels"].source == "unavailable"  # not filled: not a model input


def test_missing_risk_inputs_show_the_value_the_model_fills_in(engine, model_path) -> None:
    result = twin(engine, "hungary-0001", model_path)  # cholesterol is missing (-9)
    cholesterol = result.parameters["cholesterol"]
    assert cholesterol.source == "imputed" and cholesterol.value is not None
    assert "typical training value" in cholesterol.note
    assert "cholesterol" not in result.risk_features()  # the model imputes it itself


def test_ptbxl_twin_uses_the_latest_ecg_and_has_no_clinical_values(engine, model_path) -> None:
    result = twin(engine, "100", model_path)
    assert result.dataset == "ptbxl" and [entry.record_id for entry in result.history] == ["1", "2"]
    assert result.latest_record == "2"
    assert (result.value("age"), result.value("height")) == (57, 165)
    assert result.parameters["age"].timestamp == datetime(1991, 1, 1, 9, 0)
    assert result.parameters["weight"].source == "unavailable"  # missing in the latest ECG record
    for name in ("systolic_bp", "cholesterol", "chest_pain_type", "spo2", "fasting_glucose", "diastolic_bp"):
        assert result.parameters[name].source == "unavailable", name
    risk = result.parameters["cardiac_risk"]
    assert risk.source == "unavailable" and "does not record" in risk.note


def test_patients_of_different_datasets_are_never_combined(engine, model_path) -> None:
    uci, ecg = twin(engine, "cleveland-0001", model_path), twin(engine, "100", model_path)
    assert uci.database_patient_id != ecg.database_patient_id
    assert all(uci.parameters[name].source == "unavailable" for name in ("heart_rate", "ecg_norm", "height"))
    assert not any(p.source_dataset == "ptbxl" for p in uci.parameters.values())
    assert not any(p.source_dataset == "heart_disease" for p in ecg.parameters.values())


def test_unknown_patient_and_dataset_filter(engine, model_path) -> None:
    with pytest.raises(TwinError, match="no patient"):
        twin(engine, "cleveland-9999", model_path)
    with pytest.raises(TwinError):
        twin(engine, "100", model_path, dataset="heart_disease")


def test_ecg_values_are_labelled_measured_and_predicted(engine, model_path, monkeypatch) -> None:
    from models.ecg import predict as ecg_predict

    fake = ecg_predict.ECGResult(
        record="2", probabilities={"NORM": 0.9, "MI": 0.1, "STTC": 0.05, "CD": 0.02, "HYP": 0.01},
        predicted_classes=["NORM"], heart_rate_bpm=64.0,
        hrv=ecg_predict.HeartRateVariability(beats=11, mean_rr_ms=937.5, sdnn_ms=None, rmssd_ms=25.0),
        quality=ecg_predict.SignalQuality(status="ok", issues=[]), model_name="ecg", model_version="0",
    )
    monkeypatch.setattr(ecg_predict, "analyze_ecg", lambda record: fake)
    with session_scope(engine) as session:
        result = build_twin(session, "100", model_path=model_path, use_ecg_model=True)
    assert (result.value("heart_rate"), result.parameters["heart_rate"].source) == (64.0, "measured")
    assert result.parameters["hrv_sdnn"].source == "unavailable"  # None is never turned into a number
    assert (result.value("ecg_norm"), result.parameters["ecg_norm"].source) == (0.9, "predicted")


# --- labels --------------------------------------------------------------------------------


def test_every_value_has_a_source_label(engine, model_path) -> None:
    for patient in ("cleveland-0001", "va_long_beach-0001", "200"):
        baseline = twin(engine, patient, model_path)
        scenario = simulate(baseline, {"spo2": 97}, model_path).scenario
        for result in (baseline, scenario):
            assert set(result.parameters) == set(PARAMETERS)
            for name, parameter in result.parameters.items():
                assert parameter.source in SOURCES, name
                assert (parameter.value is None) == (parameter.source == "unavailable"), name


def test_a_value_needs_a_source_that_fits() -> None:
    with pytest.raises(ValueError):
        Parameter(value=98, unit="%", source="unavailable", source_dataset=None, timestamp=None)
    with pytest.raises(ValueError):
        Parameter(value=None, unit="%", source="measured", source_dataset=None, timestamp=None)


# --- simulation ------------------------------------------------------------------------------


def test_empty_scenario_gives_identical_risk(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {}, model_path)
    assert result.baseline_risk.probability == result.scenario_risk.probability
    assert result.baseline_risk.probability == baseline.value("cardiac_risk")
    assert result.risk_difference == 0 and result.changes == []
    assert result.scenario.parameters["cardiac_risk"].source == "simulated"
    assert result.baseline_risk.source == "predicted"


def test_scenario_changes_only_what_was_asked(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {"trestbps": 120, "chol": 190}, model_path)
    assert result.scenario.value("systolic_bp") == 120 and result.scenario.value("cholesterol") == 190
    assert result.scenario.parameters["systolic_bp"].source == "simulated"
    assert set(result.changed_risk_features) == {"systolic_bp", "cholesterol"}
    assert result.changes[0].before == 140 and result.changes[0].before_source == "measured"
    for name in set(PARAMETERS) - {"systolic_bp", "cholesterol", "cardiac_risk"}:
        assert result.scenario.parameters[name] == baseline.parameters[name], name
    assert result.risk_difference == round(
        result.scenario_risk.probability - result.baseline_risk.probability, 4)
    assert simulate(baseline, {"trestbps": 120, "chol": 190}, model_path).scenario_risk == result.scenario_risk


def test_values_the_risk_model_does_not_use_cannot_change_the_risk(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {"spo2": 95, "diastolic_bp": 85, "heart_rate": 70}, model_path)
    assert result.risk_difference == 0
    assert result.not_used_by_risk_model == ["spo2", "diastolic_bp", "heart_rate"]
    assert any("spo2 is not used by the risk model" in line for line in result.assumptions)
    assert any("no measured baseline" in line for line in result.assumptions)


def test_unavailable_values_stay_unavailable(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {"trestbps": 130}, model_path)
    for name in ("spo2", "fasting_glucose", "diastolic_bp", "heart_rate", "hrv_sdnn", "ecg_mi"):
        assert result.scenario.parameters[name].source == "unavailable", name
    ptb = simulate(twin(engine, "100", model_path), {"heart_rate": 80}, model_path)
    assert ptb.baseline_risk is None and ptb.scenario_risk is None and ptb.risk_difference is None
    assert ptb.scenario.parameters["cardiac_risk"].source == "unavailable"
    assert ptb.scenario.parameters["cholesterol"].source == "unavailable"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"spo2": 140}, "outside the plausible range"),
        ({"systolic_bp": 400}, "outside the plausible range"),
        ({"trestbps": -10}, "outside the plausible range"),
        ({"cholesterol": float("nan")}, "finite"),
        ({"cholesterol": "high"}, "give a number"),
        ({"max_heart_rate": True}, "give a number"),
        ({"chest_pain_type": 5}, "must be one of"),
        ({"exercise_angina": "maybe"}, "yes or no"),
        ({"sex": "female"}, "cannot be changed"),
        ({"cardiac_risk": 0.1}, "cannot be changed"),
        ({"bmi": 25}, "unknown parameter"),
        ({"trestbps": 120, "systolic_bp": 125}, "set twice"),
    ],
)
def test_implausible_scenarios_are_rejected(engine, model_path, changes, message) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    with pytest.raises(ScenarioError, match=message):
        simulate(baseline, changes, model_path)


def test_text_values_from_the_command_line_are_converted(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {"exang": "yes", "cp": "4", "oldpeak": "1.5"}, model_path)
    assert result.scenario.value("exercise_angina") is True
    assert result.scenario.value("chest_pain_type") == 4
    assert result.scenario.value("st_depression") == 1.5


def test_sensitivity_changes_one_value_at_a_time(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    points = sensitivity(baseline, "trestbps", range(100, 181, 20), model_path)
    assert [p.value for p in points] == [100, 120, 140, 160, 180]
    assert all(0 <= p.probability <= 1 and p.source == "simulated" for p in points)
    at_baseline = next(p for p in points if p.value == baseline.value("systolic_bp"))
    assert at_baseline.probability == baseline.value("cardiac_risk")
    assert points == sensitivity(baseline, "trestbps", range(100, 181, 20), model_path)
    with pytest.raises(ScenarioError, match="numeric"):
        sensitivity(baseline, "exercise_angina", [0, 1], model_path)
    with pytest.raises(ScenarioError, match="no risk prediction"):
        sensitivity(twin(engine, "100", model_path), "heart_rate", [60, 80], model_path)


# --- storage and measured data ---------------------------------------------------------------------


def test_simulation_never_modifies_measured_rows(engine, model_path) -> None:
    before = measured_rows(engine)
    with session_scope(engine) as session:
        baseline = build_twin(session, "va_long_beach-0001", model_path=model_path, use_ecg_model=False)
        result = simulate(baseline, {"trestbps": 125, "chol": 300, "age": 70}, model_path)
        sensitivity(baseline, "chol", [150, 250, 350], model_path)
        save_simulation(session, result)
        save_twin(session, baseline, model_path)
    assert measured_rows(engine) == before


def test_saving_refuses_when_measured_data_was_changed(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    with pytest.raises(MeasuredDataError), session_scope(engine) as session:
        record = session.scalar(select(ClinicalRecord))
        record.cholesterol = 999
        save_twin(session, baseline, model_path)
    assert count(engine, DigitalTwinState) == 0
    with session_scope(engine) as session:
        assert session.scalar(select(func.max(ClinicalRecord.cholesterol))) != 999


def test_saved_run_links_states_and_predictions(engine, model_path) -> None:
    baseline = twin(engine, "cleveland-0001", model_path)
    result = simulate(baseline, {"trestbps": 120}, model_path)
    with session_scope(engine) as session:
        run_id = save_simulation(session, result)
    with session_scope(engine) as session:
        run = session.get(SimulationRun, run_id)
        assert (run.baseline_state.kind, run.scenario_state.kind) == ("baseline", "scenario")
        assert run.changes[0]["parameter"] == "systolic_bp" and run.risk_difference == result.risk_difference
        assert run.scenario_state.state["parameters"]["systolic_bp"]["source"] == "simulated"
        found = {p.source: p for p in run.predictions}
        assert set(found) == {"predicted", "simulated"}
        assert found["simulated"].probability == result.scenario_risk.probability
        assert found["simulated"].twin_state_id == run.scenario_state_id
        assert found["predicted"].input_features["resting_bp"] == 140
        assert (found["predicted"].model_name, found["predicted"].model_version) == ("synthetic", "0")


def test_saving_a_ptbxl_twin_stores_no_risk_prediction(engine, model_path) -> None:
    baseline = twin(engine, "200", model_path)
    with session_scope(engine) as session:
        save_simulation(session, simulate(baseline, {}, model_path))
    assert count(engine, SimulationRun) == 1 and count(engine, CardiacRiskPrediction) == 0


def test_a_simulated_prediction_needs_a_run(engine) -> None:
    with pytest.raises(IntegrityError), session_scope(engine) as session:
        patient = session.scalar(select(Patient))
        session.add(CardiacRiskPrediction(
            patient_id=patient.id, source="simulated", probability=0.5, predicted_label="heart_disease",
            model_name="m", model_version="0", input_features={}, imputed_features=[],
        ))


# --- migration -------------------------------------------------------------------------------------


@needs_postgres
def test_migration_0002_upgrades_and_downgrades_cleanly(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
    get_settings.cache_clear()
    config = Config(PROJECT_ROOT / "alembic.ini")
    engine = create_engine(POSTGRES_URL)
    new = {"digital_twin_states", "simulation_runs", "cardiac_risk_predictions"}
    measured = {"datasets", "patients", "clinical_records", "ecg_records"}
    try:
        assert not inspect(engine).get_table_names(), "TEST_DATABASE_URL must be an empty database"
        command.upgrade(config, "0001")
        with engine.begin() as connection:  # measured data must survive the upgrade and downgrade
            connection.exec_driver_sql(
                "INSERT INTO datasets (key, name, version, licence, homepage, is_synthetic) "
                "VALUES ('synthetic', 'synthetic', '0', 'none', 'none', true)")
        command.upgrade(config, "head")
        assert new | measured <= set(inspect(engine).get_table_names())
        command.check(config)
        command.downgrade(config, "0001")
        assert set(inspect(engine).get_table_names()) == measured | {"alembic_version"}
        with engine.connect() as connection:
            assert connection.exec_driver_sql("SELECT count(*) FROM datasets").scalar() == 1
        command.upgrade(config, "head")
        command.downgrade(config, "base")
        assert inspect(engine).get_table_names() == ["alembic_version"]
    finally:
        with engine.begin() as connection:
            for table in [*new, "ecg_records", "clinical_records", "patients", "datasets", "alembic_version"]:
                connection.exec_driver_sql(f"DROP TABLE IF EXISTS {table} CASCADE")
        engine.dispose()
        get_settings.cache_clear()


def test_simulator_and_state_share_the_parameter_list() -> None:
    assert set(simulator.changeable()) < set(state.PARAMETERS)
    assert all(not math.isnan(low) for info in PARAMETERS.values()
               if info.kind == "number" for low in info.valid)
