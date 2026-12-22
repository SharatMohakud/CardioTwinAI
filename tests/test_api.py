"""Phase 8 tests: the REST API through FastAPI's TestClient.

SYNTHETIC rows on in-memory SQLite, a small synthetic risk model and a fake ECG analysis, so the
tests need neither the project database nor the trained models. With TEST_DATABASE_URL set to an
EMPTY throwaway PostgreSQL database they also run there. The real cardiotwin database is never used.
"""
from __future__ import annotations

import io
import os
from types import SimpleNamespace

import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sklearn.base import clone
from sqlalchemy import create_engine, event, func, inspect, select

from agents.monitoring_agent import agent as monitoring_module
from agents.routing_agent.graph import run_query
from api import deps
from api.main import create_app
from config.settings import PROJECT_ROOT, get_settings
from data_engineering import heart_disease, ptbxl
from data_engineering.features import select_features
from database.loaders import load_heart_disease, load_ptbxl
from database.models import AgentExecutionLog, Base, EcgUpload, SimulationRun
from database.session import session_scope
from digital_twin import state as twin_state
from digital_twin.simulator import simulate
from digital_twin.state import build_twin, risk_of
from models.cardiac_risk import predict as risk_predict
from models.cardiac_risk import train
from models.ecg import predict as ecg_predict
from tests.synthetic import clinical_table, write_heart_disease, write_ptbxl

POSTGRES_URL = os.environ.get("TEST_DATABASE_URL")
needs_postgres = pytest.mark.skipif(not POSTGRES_URL, reason="TEST_DATABASE_URL is not set")
TEST_KEY = "test-key-for-pytest-only"
KEY = {"X-API-Key": TEST_KEY}
FEATURES = {"age": 58, "sex": "male", "chest_pain_type": 4, "resting_bp": 145, "cholesterol": 260,
            "max_heart_rate": 130, "st_depression": 1.5, "exercise_angina": True}
MEASUREMENT = {"measured_at": "2026-12-01T09:00:00Z", "age": 58, "chest_pain_type": 4, "systolic_bp": 145,
               "diastolic_bp": 90, "cholesterol": 260, "max_heart_rate": 130, "st_depression": 1.5,
               "exercise_angina": True, "heart_rate": 78}


def fake_result(record: str = "fake") -> ecg_predict.ECGResult:
    return ecg_predict.ECGResult(
        record=str(record), probabilities={"NORM": 0.8, "MI": 0.1, "STTC": 0.1, "CD": 0.05, "HYP": 0.02},
        predicted_classes=["NORM"], heart_rate_bpm=72.0,
        hrv=ecg_predict.HeartRateVariability(beats=12, mean_rr_ms=833.0, sdnn_ms=30.0, rmssd_ms=25.0),
        quality=ecg_predict.SignalQuality(status="ok", issues=[]), model_name="fake_ecg", model_version="0",
    )


@pytest.fixture(scope="module")
def synthetic_bundle():
    features, target = select_features(clinical_table(), "main_no_flag")
    pipeline = train.make_pipeline("main_no_flag", clone(train.MODELS["logistic_regression"][0])).fit(features, target)
    background = pipeline.named_steps["preprocess"].transform(features).astype(float).mean()
    card = {"model_name": "synthetic", "model_version": "0", "threshold": 0.5, "features": list(features.columns)}
    return {"pipeline": pipeline, "background": background, "card": card}


@pytest.fixture(autouse=True)
def offline(monkeypatch, synthetic_bundle):
    """Synthetic risk model, fake ECG analysis, no ECG cache and a test API key: no real files or secrets."""
    monkeypatch.setattr(risk_predict, "load_model", lambda path=None: synthetic_bundle)
    monkeypatch.setattr(twin_state, "load_model", lambda path=None: synthetic_bundle)
    monkeypatch.setattr(monitoring_module, "_ecg_cache", lambda path=None: None)
    monkeypatch.setattr(ecg_predict, "analyze_ecg", lambda record, *a, **k: fake_result(record))

    def fake_signal(signal, rate, record="upload", model_folder=None):
        ecg_predict.check_signal(np.asarray(signal), rate)  # the real input checks still run
        return fake_result(record)

    monkeypatch.setattr(ecg_predict, "analyze_signal", fake_signal)
    monkeypatch.setattr(deps, "get_settings", lambda: SimpleNamespace(api_key=TEST_KEY))


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=needs_postgres)])
def engine(request, tmp_path):
    if request.param == "sqlite":
        # One shared in-memory database for every thread the TestClient uses.
        from sqlalchemy.pool import StaticPool

        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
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


@pytest.fixture
def client(engine, tmp_path):
    with TestClient(create_app(engine, upload_dir=tmp_path / "uploads" / "ecg"), raise_server_exceptions=False) as c:
        yield c


def count(engine, model) -> int:
    with session_scope(engine) as session:
        return session.scalar(select(func.count()).select_from(model))


def app_patient(client, **extra) -> str:
    response = client.post("/patients", headers=KEY, json={"sex": "female", "is_synthetic": True, **extra})
    assert response.status_code == 201, response.text
    return response.json()["patient_id"]


# --- health, auth and errors -----------------------------------------------------------------------


def test_health_needs_no_key(client) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["database"] == "ok"


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
@pytest.mark.parametrize("path", ["/patients", "/analytics/summary", "/agent/history", "/patients/cleveland-0001/twin"])
def test_missing_or_wrong_key_is_401(client, headers, path) -> None:
    response = client.get(path, headers=headers)
    assert response.status_code == 401
    error = response.json()["error"]
    assert error["code"] == "unauthorized" and error["request_id"]
    assert response.headers["X-Request-ID"] == error["request_id"]


def test_placeholder_key_refuses_everything(client, monkeypatch) -> None:
    monkeypatch.setattr(deps, "get_settings", lambda: SimpleNamespace(api_key="change_me"))
    assert client.get("/patients", headers={"X-API-Key": "change_me"}).status_code == 503


def test_docs_are_public(client) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/patients/{patient_id}/simulations" in schema["paths"]
    assert schema["components"]["securitySchemes"]["APIKeyHeader"]["name"] == "X-API-Key"


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("get", "/patients/nobody-1", None),
        ("get", "/patients/nobody-1/twin", None),
        ("get", "/patients/nobody-1/risk", None),
        ("get", "/patients/nobody-1/measurements", None),
        ("post", "/patients/nobody-1/simulations", {"changes": {"systolic_bp": 120}}),
        ("post", "/patients/nobody-1/monitoring", None),
        ("get", "/patients/nobody-1/monitoring/events", None),
        ("post", "/ecg/records/999999/analysis", None),
        ("get", "/ecg/uploads/not-an-upload", None),
    ],
)
def test_unknown_patient_or_record_is_404(client, method, path, body) -> None:
    response = getattr(client, method)(path, headers=KEY, **({"json": body} if body is not None else {}))
    assert response.status_code == 404, response.text
    error = response.json()["error"]
    assert error["code"] == "not_found" and "Traceback" not in response.text


def test_unexpected_error_is_500_without_details(client, monkeypatch) -> None:
    from api import services

    def broken(session):
        raise RuntimeError("secret internal detail")

    monkeypatch.setattr(services, "analytics", broken)
    response = client.get("/analytics/summary", headers=KEY)
    assert response.status_code == 500
    assert "secret internal detail" not in response.text and response.json()["error"]["request_id"]


def test_cors_allows_only_the_dashboard(client) -> None:
    preflight = {"Access-Control-Request-Method": "GET", "Access-Control-Request-Headers": "X-API-Key"}
    allowed = client.options("/patients", headers={"Origin": "http://localhost:8501", **preflight})
    assert allowed.headers.get("access-control-allow-origin") == "http://localhost:8501"
    other = client.options("/patients", headers={"Origin": "http://evil.example", **preflight})
    assert "access-control-allow-origin" not in other.headers


# --- patients and measurements ---------------------------------------------------------------------


def test_list_patients_filters_and_pages(client) -> None:
    everything = client.get("/patients", headers=KEY, params={"limit": 200}).json()
    uci = client.get("/patients", headers=KEY, params={"dataset": "heart_disease", "limit": 2, "offset": 1}).json()
    first = client.get("/patients", headers=KEY, params={"dataset": "heart_disease", "limit": 3}).json()
    assert uci["limit"] == 2 and uci["offset"] == 1 and uci["items"] == first["items"][1:3]
    assert all(p["dataset"] == "heart_disease" and p["source"] == "dataset" for p in uci["items"])
    assert uci["total"] < everything["total"]
    women = client.get("/patients", headers=KEY, params={"sex": "female", "limit": 200}).json()
    assert women["items"] and all(p["sex"] == "female" for p in women["items"])
    found = client.get("/patients", headers=KEY, params={"search": "cleveland-000"}).json()
    assert found["items"] and all(p["patient_id"].startswith("cleveland-000") for p in found["items"])
    assert client.get("/patients", headers=KEY, params={"limit": 0}).status_code == 422


def test_app_patient_crud(client) -> None:
    created = client.post("/patients", headers=KEY, json={"sex": "male", "is_synthetic": True})
    assert created.status_code == 201
    body = created.json()
    assert body["source"] == "app" and body["is_synthetic"] and body["dataset"] == "app_synthetic"
    assert body["patient_id"] == "test-000001" and body["records"] == 0
    patient_id = body["patient_id"]

    assert client.get(f"/patients/{patient_id}", headers=KEY).json() == body
    real = client.post("/patients", headers=KEY, json={"sex": "female", "patient_id": "app-anna-1"}).json()
    assert real["dataset"] == "app" and not real["is_synthetic"]

    updated = client.patch(f"/patients/{patient_id}", headers=KEY, json={"sex": "female"})
    assert updated.status_code == 200 and updated.json()["sex"] == "female"
    listed = client.get("/patients", headers=KEY, params={"dataset": "app_synthetic"}).json()
    assert [p["patient_id"] for p in listed["items"]] == [patient_id]

    duplicate = client.post("/patients", headers=KEY, json={"sex": "male", "patient_id": "app-anna-1"})
    assert duplicate.status_code == 409 and duplicate.json()["error"]["code"] == "conflict"
    assert client.post("/patients", headers=KEY, json={"sex": "other"}).status_code == 422
    assert client.post("/patients", headers=KEY, json={"sex": "male", "extra": 1}).status_code == 422


def test_dataset_patients_are_read_only(client) -> None:
    response = client.patch("/patients/cleveland-0001", headers=KEY, json={"sex": "female"})
    assert response.status_code == 409 and "read-only" in response.json()["error"]["message"]
    response = client.post("/patients/cleveland-0001/measurements", headers=KEY, json={"systolic_bp": 120})
    assert response.status_code == 409
    assert client.get("/patients/cleveland-0001", headers=KEY).json()["sex"] == "male"


def test_measurements_are_stored_and_listed(client) -> None:
    patient_id = app_patient(client)
    assert client.get(f"/patients/{patient_id}/measurements", headers=KEY).json() == []
    first = client.post(f"/patients/{patient_id}/measurements", headers=KEY, json=MEASUREMENT)
    assert first.status_code == 201, first.text
    later = {"measured_at": "2026-12-15T09:00:00Z", "systolic_bp": 135, "heart_rate": 82}
    assert client.post(f"/patients/{patient_id}/measurements", headers=KEY, json=later).status_code == 201
    history = client.get(f"/patients/{patient_id}/measurements", headers=KEY).json()
    assert [entry["values"]["systolic_bp"] for entry in history] == [145, 135]
    assert history[0]["recorded_at"].startswith("2026-12-01") and history[0]["source"] == "measured"

    twin = client.get(f"/patients/{patient_id}/twin", headers=KEY).json()
    assert twin["parameters"]["systolic_bp"]["value"] == 135
    assert twin["parameters"]["systolic_bp"]["source"] == "measured"
    assert twin["parameters"]["cholesterol"]["source"] in {"imputed", "unavailable"}  # not in the latest record
    assert client.get(f"/patients/{patient_id}", headers=KEY).json()["records"] == 2


@pytest.mark.parametrize(
    "body",
    [
        {"systolic_bp": 500},
        {"heart_rate": -5},
        {"spo2": 130},
        {"chest_pain_type": 9},
        {"systolic_bp": "high"},
        {},
        {"note": "nothing measured"},
        {"systolic_bp": 120, "unknown_value": 1},
    ],
)
def test_invalid_measurement_is_422(client, body) -> None:
    patient_id = app_patient(client)
    response = client.post(f"/patients/{patient_id}/measurements", headers=KEY, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "validation_error"
    assert client.get(f"/patients/{patient_id}/measurements", headers=KEY).json() == []


# --- risk, twin, simulations: same results as the Python functions ----------------------------------


def test_risk_from_features_matches_predict_risk(client) -> None:
    response = client.post("/risk/predict", headers=KEY, json=FEATURES)
    assert response.status_code == 200
    assert response.json() == risk_predict.predict_risk(FEATURES).model_dump(mode="json")
    bad = client.post("/risk/predict", headers=KEY, json={**FEATURES, "age": 400})
    assert bad.status_code == 422


def test_stored_patient_risk_matches_risk_of(client, engine) -> None:
    response = client.get("/patients/cleveland-0001/risk", headers=KEY)
    assert response.status_code == 200, response.text
    with session_scope(engine) as session:
        expected, _ = risk_of(build_twin(session, "cleveland-0001", use_ecg_model=False))
    assert response.json()["risk"] == expected.model_dump(mode="json")
    assert response.json()["saved_state_id"] is not None
    predictions = client.get("/patients/cleveland-0001/predictions", headers=KEY).json()
    assert predictions[0]["probability"] == expected.probability and predictions[0]["source"] == "predicted"


def test_app_patient_risk(client) -> None:
    patient_id = app_patient(client)
    no_data = client.get(f"/patients/{patient_id}/risk", headers=KEY)
    assert no_data.status_code == 409 and no_data.json()["error"]["code"] == "no_measurements"
    client.post(f"/patients/{patient_id}/measurements", headers=KEY, json=MEASUREMENT)
    response = client.get(f"/patients/{patient_id}/risk", headers=KEY, params={"save": False})
    assert response.status_code == 200
    expected = risk_predict.predict_risk({**FEATURES, "sex": "female"})
    assert response.json()["risk"]["probability"] == expected.probability


def test_ptbxl_patient_risk_is_conflict(client) -> None:
    ptbxl_id = client.get("/patients", headers=KEY, params={"dataset": "ptbxl", "limit": 1}).json()["items"][0]
    response = client.get(f"/patients/{ptbxl_id['patient_id']}/risk", headers=KEY)
    assert response.status_code == 409
    assert "risk model needs" in response.json()["error"]["message"]


def test_simulation_matches_simulate(client, engine) -> None:
    response = client.post("/patients/cleveland-0001/simulations", headers=KEY,
                           json={"changes": {"systolic_bp": 120, "cholesterol": 200}})
    assert response.status_code == 201, response.text
    body = response.json()
    with session_scope(engine) as session:
        expected = simulate(build_twin(session, "cleveland-0001", use_ecg_model=False),
                            {"systolic_bp": 120, "cholesterol": 200})
    assert body["result"]["baseline_risk"] == expected.baseline_risk.model_dump(mode="json")
    assert body["result"]["scenario_risk"] == expected.scenario_risk.model_dump(mode="json")
    assert body["result"]["risk_difference"] == expected.risk_difference
    assert body["run_id"] is not None and count(engine, SimulationRun) == 1
    runs = client.get("/patients/cleveland-0001/simulations", headers=KEY).json()
    assert runs[0]["run_id"] == body["run_id"] and runs[0]["risk_difference"] == expected.risk_difference

    unsaved = client.post("/patients/cleveland-0001/simulations", headers=KEY,
                          json={"changes": {"systolic_bp": 120}, "save": False})
    assert unsaved.json()["run_id"] is None and count(engine, SimulationRun) == 1


@pytest.mark.parametrize("changes", [{"systolic_bp": 900}, {"no_such_value": 1}, {"sex": "female"}])
def test_invalid_simulation_is_422(client, changes) -> None:
    response = client.post("/patients/cleveland-0001/simulations", headers=KEY, json={"changes": changes})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "invalid_scenario"


def test_sensitivity(client) -> None:
    body = {"parameter": "systolic_bp", "start": 110, "stop": 150, "step": 20}
    response = client.post("/patients/cleveland-0001/sensitivity", headers=KEY, json=body)
    assert response.status_code == 200, response.text
    assert [p["value"] for p in response.json()["points"]] == [110, 130, 150]
    too_many = client.post("/patients/cleveland-0001/sensitivity", headers=KEY,
                           json={**body, "stop": 10000, "step": 1})
    assert too_many.status_code == 422


# --- ECG -------------------------------------------------------------------------------------------


def test_stored_ecg_analysis(client) -> None:
    patient = client.get("/patients", headers=KEY, params={"dataset": "ptbxl", "limit": 1}).json()["items"][0]
    response = client.get(f"/patients/{patient['patient_id']}/ecg", headers=KEY)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["result"]["model_name"] == "fake_ecg" and body["ecg_id"]
    again = client.post(f"/ecg/records/{body['ecg_id']}/analysis", headers=KEY)
    assert again.status_code == 200 and again.json()["ecg_id"] == body["ecg_id"]
    assert client.get("/patients/cleveland-0001/ecg", headers=KEY).status_code == 409


def npy_bytes(array: np.ndarray, allow_pickle: bool = False) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array, allow_pickle=allow_pickle)
    return buffer.getvalue()


def test_npy_upload_is_stored(client, engine, tmp_path) -> None:
    signal = np.random.default_rng(0).normal(0, 0.1, (1000, 12)).astype(np.float32)
    response = client.post("/ecg/uploads", headers=KEY, data={"sampling_rate": "100"},
                           files={"files": ("my_ecg.npy", npy_bytes(signal), "application/octet-stream")})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["file_format"] == "npy" and body["samples"] == 1000 and body["leads"] == 12
    assert body["result"]["model_name"] == "fake_ecg"
    assert (tmp_path / "uploads" / "ecg" / body["upload_id"] / "signal.npy").exists()
    assert count(engine, EcgUpload) == 1
    stored = client.get(f"/ecg/uploads/{body['upload_id']}", headers=KEY).json()
    assert stored["sha256"] == body["sha256"] and stored["result"] == body["result"]


def test_wfdb_upload_is_stored(client, engine, tmp_path) -> None:
    import wfdb

    folder = tmp_path / "wfdb"
    folder.mkdir()
    signal = np.random.default_rng(1).normal(0, 0.1, (1000, 12))
    wfdb.wrsamp("rec_1", fs=100, units=["mV"] * 12, sig_name=list(ecg_predict.LEADS), p_signal=signal,
                fmt=["16"] * 12, write_dir=str(folder))
    files = [("files", (name, (folder / name).read_bytes(), "application/octet-stream"))
             for name in ("rec_1.hea", "rec_1.dat")]
    patient = app_patient(client)
    response = client.post("/ecg/uploads", headers=KEY, files=files, data={"patient_id": patient})
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["file_format"] == "wfdb" and body["sampling_rate"] == 100 and body["patient_id"] == patient


@pytest.mark.parametrize(
    ("files", "data", "fragment"),
    [
        ([("files", ("ecg.txt", b"1,2,3", "text/plain"))], {}, "one .npy file"),
        ([("files", ("ecg.npy", b"", "application/octet-stream"))], {"sampling_rate": "100"}, "empty"),
        ([("files", ("ecg.npy", b"not numpy", "application/octet-stream"))], {"sampling_rate": "100"}, "readable"),
        ([("files", ("ecg.npy", npy_bytes(np.zeros((1000, 12))), "application/octet-stream"))], {}, "sampling_rate"),
        ([("files", ("ecg.npy", npy_bytes(np.zeros((1000, 3))), "application/octet-stream"))],
         {"sampling_rate": "100"}, "shape"),
        ([("files", ("ecg.npy", npy_bytes(np.zeros((200, 12))), "application/octet-stream"))],
         {"sampling_rate": "100"}, "shorter"),
        ([("files", ("ecg.npy", npy_bytes(np.full((1000, 12), np.nan)), "application/octet-stream"))],
         {"sampling_rate": "100"}, "missing"),
        ([("files", ("ecg.npy", npy_bytes(np.array([{"a": 1}], dtype=object), allow_pickle=True),
                     "application/octet-stream"))], {"sampling_rate": "100"}, "readable"),
        ([("files", ("ecg.npy", npy_bytes(np.zeros((1000, 12))), "application/octet-stream"))],
         {"sampling_rate": "5"}, "sampling rate"),
        ([("files", ("a.hea", b"a 12 100 1000\n", "text/plain")), ("files", ("b.dat", b"\0" * 10, "x"))], {},
         "one .hea and one .dat"),
        ([("files", ("a.hea", b"this is not a header", "text/plain")), ("files", ("a.dat", b"\0" * 10, "x"))],
         {}, "header"),
        ([("files", ("big.npy", b"\0" * (5 * 1024 * 1024 + 10), "application/octet-stream"))],
         {"sampling_rate": "100"}, "larger than"),
    ],
)
def test_bad_ecg_upload_is_rejected(client, engine, tmp_path, files, data, fragment) -> None:
    response = client.post("/ecg/uploads", headers=KEY, files=files, data=data)
    assert response.status_code == 422, response.text
    assert fragment in response.json()["error"]["message"]
    assert count(engine, EcgUpload) == 0
    folder = tmp_path / "uploads" / "ecg"
    assert not folder.exists() or not any(folder.iterdir())  # nothing is kept from a rejected upload


def test_ecg_signal_for_plotting(client, monkeypatch) -> None:
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 0.02, (1000, 12)).astype(np.float32)
    for beat in range(40, 1000, 80):  # a sharp beat every 0.8 s: 75 bpm
        signal[beat - 2: beat + 3] += np.array([0.3, 0.8, 1.5, 0.8, 0.3], dtype=np.float32)[:, None]
    monkeypatch.setattr(ecg_predict, "read_ecg", lambda record: (signal, 100))
    patient = client.get("/patients", headers=KEY, params={"dataset": "ptbxl", "limit": 1}).json()["items"][0]
    ecg_id = client.get(f"/patients/{patient['patient_id']}/measurements", headers=KEY).json()[-1]["record_id"]
    body = client.get(f"/ecg/records/{ecg_id}/signal", headers=KEY).json()
    assert list(body["leads"]) == list(ecg_predict.LEADS) and len(body["leads"]["II"]) == 1000
    assert body["sampling_rate"] == 100 and body["seconds"] == 10 and body["source"] == "measured"
    assert len(body["r_peaks_s"]) == 12 and body["heart_rate_bpm"] == 75.0
    assert np.allclose(np.diff(body["r_peaks_s"]), 0.8, atol=0.02)
    short = client.get(f"/ecg/records/{ecg_id}/signal", headers=KEY, params={"seconds": 2.5}).json()
    assert len(short["leads"]["I"]) == 250
    assert client.get(f"/ecg/records/{ecg_id}/signal", headers=KEY, params={"seconds": 60}).status_code == 422
    assert client.get("/ecg/records/999999/signal", headers=KEY).status_code == 404


def test_model_evaluation_and_figures(client) -> None:
    body = client.get("/analytics/models", headers=KEY).json()
    assert set(body) == {"cardiac_risk", "ecg", "figures"}
    for name in ("cardiac_risk", "ecg"):  # the committed model cards and metrics
        assert body[name]["card"]["model_name"] and body[name]["metrics"]["test"]
    for name in body["figures"]:
        response = client.get(f"/analytics/figures/{name}", headers=KEY)
        assert response.status_code == 200 and response.headers["content-type"] == "image/png"
        assert response.content[:4] == b"\x89PNG"
    for bad in ["model_card", "..%2F..%2F.env", "shap_xgboost"]:  # only listed figures are served
        assert client.get(f"/analytics/figures/{bad}", headers=KEY).status_code == 404
    assert client.get("/analytics/models").status_code == 401


# --- monitoring, agent, analytics ------------------------------------------------------------------


def test_monitoring_run_and_events(client) -> None:
    patient_id = app_patient(client)
    client.post(f"/patients/{patient_id}/measurements", headers=KEY,
                json={"measured_at": "2026-12-20T09:00:00Z", "systolic_bp": 190, "heart_rate": 120})
    response = client.post(f"/patients/{patient_id}/monitoring", headers=KEY)
    assert response.status_code == 200, response.text
    body = response.json()
    flagged = {event["parameter"]: event["severity"] for event in body["events"]}
    assert flagged.get("systolic_bp") == "critical" and "heart_rate" in flagged
    stored = client.get(f"/patients/{patient_id}/monitoring/events", headers=KEY).json()
    assert {e["parameter"] for e in stored} >= {"systolic_bp", "heart_rate"}


def test_agent_query_matches_run_query_and_is_in_history(client, engine) -> None:
    query = "Analyze the cardiac risk of patient cleveland-0001"
    response = client.post("/agent/query", headers=KEY, json={"query": query})
    assert response.status_code == 200, response.text
    body = response.json()
    direct = run_query(query, engine=engine)
    assert body["answer"] == direct["answer"] and body["status"] == direct["status"] == "ok"
    assert [s["agent"] for s in body["sections"]] == [s["agent"] for s in direct["sections"]]
    assert count(engine, AgentExecutionLog) == 2

    history = client.get("/agent/history", headers=KEY, params={"limit": 5}).json()
    assert {body["run_id"], direct["run_id"]} == {h["run_id"] for h in history}
    assert history[0]["trace"] and history[0]["query"] == query
    by_patient = client.get("/agent/history", headers=KEY, params={"patient_id": "cleveland-0001"}).json()
    assert len(by_patient) == 2
    assert client.post("/agent/query", headers=KEY, json={"query": ""}).status_code == 422


def test_analytics_shape(client) -> None:
    patient_id = app_patient(client)
    client.post(f"/patients/{patient_id}/measurements", headers=KEY, json=MEASUREMENT)
    client.post("/agent/query", headers=KEY, json={"query": "Analyze the cardiac risk of patient cleveland-0001"})
    body = client.get("/analytics/summary", headers=KEY).json()
    assert set(body) == {"datasets", "counts", "class_balance", "models", "recent_agent_runs"}
    assert body["datasets"]["heart_disease"]["is_synthetic"] and body["datasets"]["app_synthetic"]["patients"] == 1
    assert body["counts"]["app_measurements"] == 1 and body["counts"]["agent_runs"] == 1
    balance = body["class_balance"]["heart_disease"]
    assert balance["with_disease"] + balance["without_disease"] == body["counts"]["clinical_records"]
    assert sum(site["records"] for site in balance["by_site"].values()) == body["counts"]["clinical_records"]
    assert isinstance(body["class_balance"]["ptbxl"]["superclasses"], dict)
    for card in body["models"].values():  # read from the committed model cards
        assert {"model", "trained_at", "test"} <= set(card)
    assert body["recent_agent_runs"][0]["status"] == "ok"


@needs_postgres
def test_migration_0004_upgrades_and_downgrades_cleanly(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", POSTGRES_URL)
    get_settings.cache_clear()
    config = Config(PROJECT_ROOT / "alembic.ini")
    engine = create_engine(POSTGRES_URL)
    new = {"app_measurements", "ecg_uploads"}
    try:
        assert not inspect(engine).get_table_names(), "TEST_DATABASE_URL must be an empty database"
        command.upgrade(config, "head")
        before = set(inspect(engine).get_table_names())
        assert new <= before
        command.check(config)  # the models and the migrations agree
        command.downgrade(config, "0003")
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
