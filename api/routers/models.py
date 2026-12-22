"""Risk, ECG, digital twin, simulations and monitoring. Each endpoint calls the existing module."""
from __future__ import annotations

from datetime import UTC, datetime

from fastapi import APIRouter, File, Form, Query, Request, UploadFile, status
from sqlalchemy.orm import Session

from agents.monitoring_agent.agent import monitoring_agent
from api import services
from api.deps import SessionDep
from api.errors import ConflictError, InvalidInputError
from api.schemas.results import (
    EcgAnalysis,
    EcgSignal,
    EcgUploadOut,
    EventOut,
    MonitoringOut,
    PredictionOut,
    RiskRequest,
    RunOut,
    SensitivityOut,
    SensitivityRequest,
    SimulationOut,
    SimulationRequest,
    StoredRisk,
)
from data_engineering.sources import PTBXL
from digital_twin.simulator import DISCLAIMER, ScenarioError, sensitivity, simulate
from digital_twin.state import TwinState, build_twin, risk_of
from digital_twin.storage import save_simulation, save_twin
from models.cardiac_risk.predict import RiskResult, predict_risk

risk = APIRouter(tags=["risk"])
ecg = APIRouter(tags=["ecg"])
twin = APIRouter(tags=["digital twin"])
monitoring = APIRouter(tags=["monitoring"])
MAX_SWEEP_POINTS = 200


# --- risk -------------------------------------------------------------------------------------------


@risk.post("/risk/predict", response_model=RiskResult, summary="Predict risk from posted features (not stored)")
def predict_from_features(request: RiskRequest) -> RiskResult:
    return predict_risk(request.model_dump())


@risk.get("/patients/{patient_id}/risk", response_model=StoredRisk,
          summary="Predict risk from the patient's latest stored measurements")
def patient_risk(patient_id: str, dataset: str | None = None, save: bool = True,
                 session: Session = SessionDep) -> StoredRisk:
    state = build_twin(session, patient_id, dataset, use_ecg_model=False)
    result, reason = risk_of(state)
    if result is None:
        raise ConflictError(reason)
    state_id = save_twin(session, state) if save else None
    return StoredRisk(patient_id=state.patient_id, risk=result, saved_state_id=state_id)


@risk.get("/patients/{patient_id}/predictions", response_model=list[PredictionOut],
          summary="Stored risk predictions, newest first")
def list_predictions(patient_id: str, dataset: str | None = None, limit: int = Query(50, ge=1, le=500),
                     session: Session = SessionDep) -> list[PredictionOut]:
    patient = services.get_patient(session, patient_id, dataset)
    return [PredictionOut.model_validate(row, from_attributes=True)
            for row in services.predictions(session, patient, limit)]


# --- ECG --------------------------------------------------------------------------------------------


def _analyze_stored(row) -> EcgAnalysis:
    from models.ecg.predict import analyze_ecg

    return EcgAnalysis(patient_id=row.patient.external_id, ecg_id=row.external_id, recorded_at=row.recorded_at,
                       result=analyze_ecg(int(row.external_id)))


@ecg.get("/patients/{patient_id}/ecg", response_model=EcgAnalysis, summary="Analyse the patient's latest ECG")
def patient_ecg(patient_id: str, dataset: str | None = None, session: Session = SessionDep) -> EcgAnalysis:
    patient = services.get_patient(session, patient_id, dataset)
    if patient.dataset.key != PTBXL.key or not patient.ecg_records:
        raise ConflictError(f"{patient.dataset.name} patient {patient_id} has no stored ECG signal")
    latest = max(patient.ecg_records, key=lambda row: (row.recorded_at, row.id))
    return _analyze_stored(latest)


@ecg.post("/ecg/records/{ecg_id}/analysis", response_model=EcgAnalysis, summary="Analyse a stored PTB-XL ECG")
def analyze_record(ecg_id: str, session: Session = SessionDep) -> EcgAnalysis:
    return _analyze_stored(services.stored_ecg(session, ecg_id))


@ecg.get("/ecg/records/{ecg_id}/signal", response_model=EcgSignal,
         summary="The first seconds of a stored PTB-XL ECG with R-peaks, for plotting")
def record_signal(ecg_id: str, seconds: float = Query(10, gt=0, le=10), session: Session = SessionDep) -> EcgSignal:
    from models.ecg.predict import LEADS, read_ecg
    from models.ecg.signal import detect_r_peaks, measure_heartbeats

    row = services.stored_ecg(session, ecg_id)
    signal, rate = read_ecg(int(row.external_id))
    signal = signal[: int(seconds * rate)]
    peaks = detect_r_peaks(signal[:, LEADS.index("II")], rate)
    return EcgSignal(
        ecg_id=row.external_id, patient_id=row.patient.external_id, recorded_at=row.recorded_at,
        sampling_rate=rate, seconds=round(len(signal) / rate, 2),
        leads={name: [round(float(v), 4) for v in signal[:, i]] for i, name in enumerate(LEADS)},
        r_peaks_s=[round(float(p) / rate, 3) for p in peaks],
        heart_rate_bpm=measure_heartbeats(signal, rate).heart_rate,
    )


@ecg.post("/ecg/uploads", response_model=EcgUploadOut, status_code=status.HTTP_201_CREATED,
          summary="Upload a WFDB .hea + .dat pair or a .npy array (samples × 12, mV) and analyse it")
async def upload_ecg(
    request: Request,
    files: list[UploadFile] = File(..., description="record.hea and record.dat, or signal.npy"),
    sampling_rate: int | None = Form(None, description="Hz; required for .npy"),
    patient_id: str | None = Form(None, description="optional patient to link the upload to"),
    session: Session = SessionDep,
) -> EcgUploadOut:
    from models.ecg.predict import analyze_signal

    if not 1 <= len(files) <= 2:
        raise InvalidInputError("upload one .npy file or one .hea and one .dat file")
    contents: dict[str, bytes] = {}
    for upload in files:
        name = (upload.filename or "").replace("\\", "/").split("/")[-1]
        if not name or name in contents:
            raise InvalidInputError("every file needs a different, non-empty name")
        contents[name] = await upload.read(services.MAX_UPLOAD_BYTES + 1)
    patient = services.get_patient(session, patient_id) if patient_id else None
    folder = request.app.state.upload_dir
    upload_id, kind, stored, names, signal, rate = services.save_upload(folder, contents, sampling_rate)
    result = analyze_signal(signal, rate, record=f"upload {upload_id}")
    row = services.record_upload(session, folder, upload_id, kind, stored, names, contents, signal, rate,
                                 patient, result.model_dump(mode="json"))
    return EcgUploadOut(upload_id=upload_id, file_format=kind, sampling_rate=rate, samples=row.samples,
                        leads=row.leads, size_bytes=row.size_bytes, sha256=row.sha256,
                        patient_id=None if patient is None else patient.external_id, result=result)


@ecg.get("/ecg/uploads/{upload_id}", response_model=EcgUploadOut, summary="A stored upload and its analysis")
def get_upload(upload_id: str, session: Session = SessionDep) -> EcgUploadOut:
    row = services.get_upload(session, upload_id)
    return EcgUploadOut(upload_id=row.upload_id, file_format=row.file_format, sampling_rate=row.sampling_rate,
                        samples=row.samples, leads=row.leads, size_bytes=row.size_bytes, sha256=row.sha256,
                        patient_id=services.patient_external_id(session, row.patient_id), result=row.analysis)


# --- digital twin and simulations --------------------------------------------------------------------


@twin.get("/patients/{patient_id}/twin", response_model=TwinState, summary="The patient's digital twin")
def get_twin(patient_id: str, dataset: str | None = None,
             ecg: bool = Query(False, description="also run the ECG model (PTB-XL patients, slower)"),
             session: Session = SessionDep) -> TwinState:
    return build_twin(session, patient_id, dataset, use_ecg_model=ecg)


@twin.post("/patients/{patient_id}/simulations", response_model=SimulationOut, status_code=status.HTTP_201_CREATED,
           summary="Run a what-if scenario (re-runs the risk model)")
def run_simulation(patient_id: str, request: SimulationRequest, dataset: str | None = None,
                   session: Session = SessionDep) -> SimulationOut:
    state = build_twin(session, patient_id, dataset, use_ecg_model=False)
    result = simulate(state, request.changes)
    run_id = save_simulation(session, result) if request.save else None
    return SimulationOut(run_id=run_id, result=result)


@twin.get("/patients/{patient_id}/simulations", response_model=list[RunOut], summary="Saved what-if runs")
def list_simulations(patient_id: str, dataset: str | None = None, limit: int = Query(50, ge=1, le=500),
                     session: Session = SessionDep) -> list[RunOut]:
    patient = services.get_patient(session, patient_id, dataset)
    return [RunOut(run_id=run.id, created_at=run.created_at, changes=run.changes, risk_difference=run.risk_difference)
            for run in services.simulation_runs(session, patient, limit)]


@twin.post("/patients/{patient_id}/sensitivity", response_model=SensitivityOut,
           summary="Predicted risk while one value changes (not stored)")
def run_sensitivity(patient_id: str, request: SensitivityRequest, dataset: str | None = None,
                    session: Session = SessionDep) -> SensitivityOut:
    if request.stop < request.start:
        raise ScenarioError("stop must not be below start")
    count = int(round((request.stop - request.start) / request.step)) + 1
    if count > MAX_SWEEP_POINTS:
        raise ScenarioError(f"at most {MAX_SWEEP_POINTS} points; use a larger step")
    state = build_twin(session, patient_id, dataset, use_ecg_model=False)
    points = sensitivity(state, request.parameter, [request.start + i * request.step for i in range(count)])
    return SensitivityOut(patient_id=state.patient_id, parameter=request.parameter, points=points, disclaimer=DISCLAIMER)


# --- monitoring -------------------------------------------------------------------------------------


@monitoring.post("/patients/{patient_id}/monitoring", response_model=MonitoringOut,
                 summary="Run the monitoring checks on the stored measurements")
def run_monitoring(patient_id: str, dataset: str | None = None, save: bool = True,
                   session: Session = SessionDep) -> MonitoringOut:
    result = monitoring_agent(session, patient_id, dataset, save=save, now=datetime.now(UTC))
    return MonitoringOut(patient_id=patient_id, summary=result.summary, events=result.details["events"],
                         counts=result.details["counts"], rules=result.details["rules"], saved=save)


@monitoring.get("/patients/{patient_id}/monitoring/events", response_model=list[EventOut],
                summary="Stored monitoring events, newest first")
def list_events(patient_id: str, dataset: str | None = None, limit: int = Query(100, ge=1, le=1000),
                session: Session = SessionDep) -> list[EventOut]:
    patient = services.get_patient(session, patient_id, dataset)
    return [EventOut.model_validate(row, from_attributes=True)
            for row in services.monitoring_events(session, patient, limit)]
