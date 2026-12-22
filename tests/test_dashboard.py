"""Phase 9 tests: the dashboard's API client, its charts and every page.

Pages run in Streamlit's AppTest against the real FastAPI app on SYNTHETIC rows in in-memory SQLite,
with the synthetic risk model and fake ECG analysis of the API tests. No server, browser, project
database or trained model is used.
"""
from __future__ import annotations

import ast
from pathlib import Path

import httpx
import numpy as np
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.pool import StaticPool
from streamlit.testing.v1 import AppTest

from api.main import create_app
from config.settings import PROJECT_ROOT
from dashboard import charts, ui
from dashboard.api_client import ApiClient, ApiError
from data_engineering import heart_disease, ptbxl
from database.loaders import load_heart_disease, load_ptbxl
from database.models import AgentExecutionLog, Base, Patient
from database.session import session_scope
from models.ecg import predict as ecg_predict
from tests.synthetic import write_heart_disease, write_ptbxl
from tests.test_api import TEST_KEY, offline, synthetic_bundle  # noqa: F401  (offline is autouse)

APP = str(PROJECT_ROOT / "dashboard" / "app.py")
PAGES = ["overview", "patients", "risk", "ecg", "twin", "monitoring", "assistant", "models", "history"]
FORBIDDEN = {"database", "models", "agents", "digital_twin", "api", "data_engineering", "sqlalchemy", "torch",
             "sklearn", "psycopg"}


def synthetic_ecg(record) -> tuple[np.ndarray, int]:
    """10 s of 12 leads at 100 Hz with a sharp beat every 0.8 s (75 bpm)."""
    rng = np.random.default_rng(0)
    signal = rng.normal(0, 0.02, (1000, 12)).astype(np.float32)
    for beat in range(40, 1000, 80):
        signal[beat - 2: beat + 3] += np.array([0.3, 0.8, 1.5, 0.8, 0.3], dtype=np.float32)[:, None]
    return signal, 100


@pytest.fixture
def engine(tmp_path):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    event.listen(engine, "connect", lambda c, _: c.execute("PRAGMA foreign_keys=ON"))
    Base.metadata.create_all(engine)
    with session_scope(engine) as session:
        load_heart_disease(session, heart_disease.build(write_heart_disease(tmp_path / "h"))[0], is_synthetic=True)
        load_ptbxl(session, ptbxl.build(write_ptbxl(tmp_path / "e"))[0], is_synthetic=True)
    yield engine
    engine.dispose()


@pytest.fixture
def api(engine, tmp_path, monkeypatch):
    """The dashboard's client, wired straight into the FastAPI app (no network)."""
    monkeypatch.setattr(ecg_predict, "read_ecg", synthetic_ecg)
    http = TestClient(create_app(engine, upload_dir=tmp_path / "uploads"), base_url="http://testserver")
    client = ApiClient("http://testserver", TEST_KEY, http=http)
    monkeypatch.setattr(ui, "_new_client", lambda: client)
    st.cache_data.clear()
    st.cache_resource.clear()
    yield client
    st.cache_data.clear()
    st.cache_resource.clear()


def open_page(page: str, dataset: str | None = None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception, at.exception
    if dataset:
        at.selectbox(key="sel_dataset").select(dataset).run()
    at.switch_page(f"app_pages/{page}.py").run()
    return at


def problems(at: AppTest) -> list[str]:
    return [str(e.value) for e in at.exception] + [e.value for e in at.error]


# --- API client ------------------------------------------------------------------------------------


def client_with(handler) -> ApiClient:
    return ApiClient("http://api.test", "secret-key-123", http=httpx.Client(
        base_url="http://api.test", transport=httpx.MockTransport(handler)))


def test_client_sends_the_key_and_returns_json() -> None:
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["key"] = request.headers.get("X-API-Key")
        seen["params"] = dict(request.url.params)
        return httpx.Response(200, json={"ok": True})

    assert client_with(handler).get("/patients", limit=5, sex=None) == {"ok": True}
    assert seen == {"key": "secret-key-123", "params": {"limit": "5"}}


def test_client_when_the_api_is_down() -> None:
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(ApiError) as caught:
        client_with(handler).get("/health")
    error = caught.value
    assert error.status is None and error.code == "api_unreachable"
    assert error.title == "The API is not reachable" and "uvicorn" in error.message


def test_client_timeout() -> None:
    def handler(request):
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(ApiError) as caught:
        client_with(handler).get("/health")
    assert caught.value.code == "timeout"


@pytest.mark.parametrize(
    ("status", "body", "title", "fragment"),
    [
        (401, {"error": {"code": "unauthorized", "message": "Missing or wrong X-API-Key header.", "request_id": "r1"}},
         "The API refused the key", "API_KEY in .env"),
        (404, {"error": {"code": "not_found", "message": "no patient 'x'", "request_id": "r2"}}, "Not found",
         "no patient 'x'"),
        (409, {"error": {"code": "conflict", "message": "read-only", "request_id": "r3"}},
         "Not possible for this record", "read-only"),
        (422, {"error": {"code": "validation_error", "message": "The request is not valid.", "request_id": "r4",
                         "details": [{"location": "body.age", "message": "too high"}]}},
         "The input was not accepted", "not valid"),
        (500, {"error": {"code": "internal_error", "message": "boom", "request_id": "r5"}}, "Server error",
         "request id"),
        (503, {"error": {"code": "unavailable", "message": "no key", "request_id": "r6"}}, "The API is not ready",
         "API_KEY"),
    ],
)
def test_client_errors(status, body, title, fragment) -> None:
    client = client_with(lambda request: httpx.Response(status, json=body))
    with pytest.raises(ApiError) as caught:
        client.get("/anything")
    error = caught.value
    assert error.status == status and error.title == title and fragment in error.message
    assert error.request_id == body["error"]["request_id"]
    assert "secret-key-123" not in error.message and "secret-key-123" not in repr(client)
    if status == 422:
        assert error.details == [{"location": "body.age", "message": "too high"}]
    if status == 500:
        assert "boom" not in error.message  # server internals stay in the server log


def test_client_non_json_error() -> None:
    client = client_with(lambda request: httpx.Response(502, text="Bad gateway", headers={"X-Request-ID": "gw"}))
    with pytest.raises(ApiError) as caught:
        client.get("/health")
    assert caught.value.status == 502 and caught.value.request_id == "gw"


# --- architecture ---------------------------------------------------------------------------------


def test_dashboard_imports_no_database_or_model_code() -> None:
    files = sorted((PROJECT_ROOT / "dashboard").rglob("*.py"))
    assert len(files) >= 12
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in FORBIDDEN, f"{path.name} imports {name}"


def test_every_page_is_registered() -> None:
    source = Path(APP).read_text(encoding="utf-8")
    for page in PAGES:
        assert f"app_pages/{page}.py" in source
        assert (PROJECT_ROOT / "dashboard" / "app_pages" / f"{page}.py").exists()


# --- charts ---------------------------------------------------------------------------------------


def test_source_styles_differ() -> None:
    measured, predicted, simulated, imputed = (charts.bar_style(s) for s in
                                               ["measured", "predicted", "simulated", "imputed"])
    assert "opacity" not in measured and predicted["opacity"] < 1
    assert simulated["pattern"]["shape"] == "x" and imputed["pattern"]["shape"] == "/"


def test_ecg_chart_marks_every_r_peak() -> None:
    signal, rate = synthetic_ecg(None)
    data = {"leads": {name: signal[:, i].tolist() for i, name in enumerate(ecg_predict.LEADS)},
            "sampling_rate": rate, "r_peaks_s": [0.4, 1.2, 2.0]}
    figure = charts.ecg_leads(data)
    assert len(figure.data) == 13 and len(figure.layout.shapes) == 3  # 12 leads + R-peak markers


# --- pages ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_for_a_uci_patient(api, page) -> None:
    at = open_page(page)
    assert not problems(at), problems(at)
    assert at.session_state["patient"]["dataset"] == "heart_disease"


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_for_a_ptbxl_patient(api, page) -> None:
    at = open_page(page, "PTB-XL ECG")
    assert not problems(at), problems(at)
    assert at.session_state["patient"]["dataset"] == "ptbxl"
    if page in ("risk", "twin"):  # the risk model does not apply: explained, not an error
        assert any("not" in info.value.lower() for info in at.info)


def test_ecg_page_shows_signal_and_analysis(api) -> None:
    at = open_page("ecg", "PTB-XL ECG")
    assert not problems(at)
    assert len(at.get("plotly_chart")) == 2  # 12-lead viewer and class probabilities
    assert any(metric.label == "Heart rate" for metric in at.metric)


def test_ecg_page_for_uci_patient_explains(api) -> None:
    at = open_page("ecg")
    assert any("no stored ECG" in info.value for info in at.info)


def test_risk_page_shows_prediction(api) -> None:
    at = open_page("risk")
    assert not problems(at)
    assert len(at.get("plotly_chart")) >= 2  # gauge and top factors
    assert any("Model inputs" in expander.label for expander in at.expander)


def test_create_app_patient_and_add_measurement(api, engine) -> None:
    at = open_page("patients")
    at.form_submit_button[0].click().run()  # "Create patient" with the defaults: synthetic, female
    assert not problems(at), problems(at)
    assert at.session_state["patient"]["patient_id"] == "test-000001"
    assert at.session_state["patient"]["is_synthetic"]
    with session_scope(engine) as session:
        assert session.scalar(select(func.count()).select_from(Patient).where(Patient.external_id == "test-000001"))

    systolic = next(widget for widget in at.number_input if widget.label.startswith("Systolic"))
    systolic.set_value(132)
    at.form_submit_button[1].click().run()
    assert not problems(at), problems(at)
    assert any("Measurement saved" in success.value for success in at.success)
    history = api.get("/patients/test-000001/measurements")
    assert [entry["values"]["systolic_bp"] for entry in history] == [132]


def test_whatif_runs_without_saving(api, engine) -> None:
    at = open_page("twin")
    systolic = next(widget for widget in at.number_input if widget.label.startswith("Systolic"))
    systolic.set_value(120.0)
    at.form_submit_button[0].click().run()
    assert not problems(at), problems(at)
    assert any(metric.label == "Change in predicted risk" for metric in at.metric)
    assert api.get("/patients/cleveland-0001/simulations") == []  # save was off


def test_assistant_answers_and_logs_the_run(api, engine) -> None:
    at = open_page("assistant")
    at.chat_input[0].set_value("Analyze the cardiac risk of this patient").run()
    assert not problems(at), problems(at)
    reply = at.session_state["chat"][-1]["response"]
    assert reply["status"] == "ok" and reply["patient_id"] == "cleveland-0001"
    with session_scope(engine) as session:
        assert session.scalar(select(func.count()).select_from(AgentExecutionLog)) == 1

    history = open_page("history")
    assert not problems(history)
    assert any("Analyze the cardiac risk" in md.value for md in history.markdown)


def test_pages_show_an_error_when_the_api_is_down(monkeypatch) -> None:
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    down = ApiClient("http://127.0.0.1:9", "k", http=httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(ui, "_new_client", lambda: down)
    st.cache_data.clear()
    st.cache_resource.clear()
    for page in ["overview", "models", "history", "risk"]:
        at = open_page(page)
        assert not at.exception, at.exception
        assert any(error.value.startswith("Nothing answered") for error in at.error)
    st.cache_resource.clear()


def test_pages_show_an_error_for_a_wrong_key(api, monkeypatch) -> None:
    wrong = ApiClient("http://testserver", "wrong-key", http=api._http)
    monkeypatch.setattr(ui, "_new_client", lambda: wrong)
    st.cache_resource.clear()
    at = open_page("overview")
    assert not at.exception
    assert any("API_KEY in .env" in error.value for error in at.error)
    assert all("wrong-key" not in error.value for error in at.error)
