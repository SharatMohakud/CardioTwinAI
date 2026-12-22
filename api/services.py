"""Database access for the API, so the routers contain no queries.

Business logic stays in the existing modules (digital_twin, agents, models); this layer only reads
and writes rows. Dataset rows (UCI, PTB-XL) are read-only here: only app patients can be changed.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from api.errors import ConflictError, InvalidInputError, NotFoundError
from api.schemas.patients import MeasurementIn, PatientCreate, PatientOut
from config.settings import PROJECT_ROOT
from data_engineering.sources import HEART_DISEASE, PTBXL
from database.models import (
    AgentExecutionLog,
    AppMeasurement,
    CardiacRiskPrediction,
    ClinicalRecord,
    Dataset,
    EcgRecord,
    EcgUpload,
    HealthMonitoringEvent,
    Patient,
    SimulationRun,
)
from digital_twin.state import APP_DATASETS, _find_patient

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
EVALUATION_DIR = PROJECT_ROOT / "docs" / "model_evaluation"
MODEL_CARDS = {
    "cardiac_risk": EVALUATION_DIR / "model_card.json",
    "ecg": EVALUATION_DIR / "ecg_model_card.json",
}
MODEL_METRICS = {
    "cardiac_risk": EVALUATION_DIR / "metrics.json",
    "ecg": EVALUATION_DIR / "ecg_metrics.json",
}
# Figures written by the Phase 4 and 5 evaluation scripts; only these names can be served.
FIGURES = {
    "roc_and_calibration": "roc_and_calibration.png",
    "logistic_coefficients": "logistic_coefficients.png",
    "permutation_importance": "permutation_importance.png",
    "ecg_results": "ecg_results.png",
    "ecg_confusion": "ecg_confusion.png",
}


# --- patients --------------------------------------------------------------------------------------


def _records(patient: Patient) -> int:
    return len(patient.clinical_records) + len(patient.ecg_records) + len(patient.app_measurements)


def patient_out(patient: Patient) -> PatientOut:
    return PatientOut(
        patient_id=patient.external_id, dataset=patient.dataset.key, dataset_name=patient.dataset.name,
        source="app" if patient.dataset.key in APP_DATASETS else "dataset",
        is_synthetic=patient.dataset.is_synthetic, sex=patient.sex, records=_records(patient),
    )


def get_patient(session: Session, patient_id: str, dataset: str | None = None) -> Patient:
    return _find_patient(session, patient_id, dataset)  # raises TwinError (404) if unknown


def list_patients(
    session: Session, dataset: str | None, sex: str | None, search: str | None, limit: int, offset: int
) -> tuple[int, list[Patient]]:
    query = select(Patient).join(Dataset)
    if dataset:
        query = query.where(Dataset.key == dataset)
    if sex:
        query = query.where(Patient.sex == sex)
    if search:
        query = query.where(Patient.external_id.startswith(search))
    total = session.scalar(select(func.count()).select_from(query.subquery()))
    found = session.scalars(query.order_by(Dataset.key, Patient.external_id).limit(limit).offset(offset)).all()
    return total, list(found)


def _app_dataset(session: Session, synthetic: bool) -> Dataset:
    key = "app_synthetic" if synthetic else "app"
    found = session.scalar(select(Dataset).where(Dataset.key == key))
    if found is None:
        found = Dataset(key=key, name=APP_DATASETS[key], version="1", licence="Entered in this app",
                        homepage="local", is_synthetic=synthetic)
        session.add(found)
        session.flush()
    return found


def create_patient(session: Session, request: PatientCreate) -> Patient:
    dataset = _app_dataset(session, request.is_synthetic)
    prefix = "test" if request.is_synthetic else "app"
    patient_id = request.patient_id
    if patient_id is None:
        count = session.scalar(select(func.count()).select_from(Patient).where(Patient.dataset_id == dataset.id))
        patient_id = f"{prefix}-{count + 1:06d}"
        while session.scalar(select(Patient.id).where(Patient.external_id == patient_id)) is not None:
            count += 1  # ids can be ahead of the count after patients were removed
            patient_id = f"{prefix}-{count + 1:06d}"
    if session.scalar(select(Patient).where(Patient.external_id == patient_id)) is not None:
        raise ConflictError(f"a patient with id {patient_id!r} already exists")
    patient = Patient(dataset=dataset, external_id=patient_id, sex=request.sex)
    session.add(patient)
    session.flush()
    return patient


def _editable(patient: Patient) -> Patient:
    if patient.dataset.key not in APP_DATASETS:
        raise ConflictError(f"{patient.dataset.name} patients are read-only; only app patients can be changed")
    return patient


def update_patient(session: Session, patient_id: str, sex: str) -> Patient:
    patient = _editable(get_patient(session, patient_id))
    patient.sex = sex
    session.flush()
    return patient


def add_measurement(session: Session, patient_id: str, request: MeasurementIn) -> AppMeasurement:
    patient = _editable(get_patient(session, patient_id))
    row = AppMeasurement(patient_id=patient.id, measured_at=request.measured_at or datetime.now(UTC),
                         note=request.note, **request.values())
    session.add(row)
    session.flush()
    session.refresh(patient)
    return row


# --- stored results --------------------------------------------------------------------------------


def predictions(session: Session, patient: Patient, limit: int) -> list[CardiacRiskPrediction]:
    return list(session.scalars(
        select(CardiacRiskPrediction).where(CardiacRiskPrediction.patient_id == patient.id)
        .order_by(CardiacRiskPrediction.id.desc()).limit(limit)))


def simulation_runs(session: Session, patient: Patient, limit: int) -> list[SimulationRun]:
    return list(session.scalars(
        select(SimulationRun).where(SimulationRun.patient_id == patient.id)
        .order_by(SimulationRun.id.desc()).limit(limit)))


def monitoring_events(session: Session, patient: Patient, limit: int) -> list[HealthMonitoringEvent]:
    return list(session.scalars(
        select(HealthMonitoringEvent).where(HealthMonitoringEvent.patient_id == patient.id)
        .order_by(HealthMonitoringEvent.id.desc()).limit(limit)))


def agent_logs(session: Session, limit: int, patient: Patient | None = None) -> list[AgentExecutionLog]:
    query = select(AgentExecutionLog)
    if patient is not None:
        query = query.where(AgentExecutionLog.patient_id == patient.id)
    return list(session.scalars(query.order_by(AgentExecutionLog.id.desc()).limit(limit)))


def stored_ecg(session: Session, ecg_id: str) -> EcgRecord:
    found = session.scalar(
        select(EcgRecord).join(Patient).join(Dataset)
        .where(Dataset.key == PTBXL.key, EcgRecord.external_id == str(ecg_id)))
    if found is None:
        raise NotFoundError(f"no PTB-XL ECG record {ecg_id!r}")
    return found


# --- ECG uploads -----------------------------------------------------------------------------------


def _check_size(name: str, content: bytes) -> None:
    if not content:
        raise InvalidInputError(f"{name} is empty")
    if len(content) > MAX_UPLOAD_BYTES:
        raise InvalidInputError(f"{name} is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB")


def save_upload(
    folder: Path, files: dict[str, bytes], sampling_rate: int | None
) -> tuple[str, str, Path, list[str], np.ndarray, int]:
    """Check the files, store them in a new folder and read the signal. Returns what the row needs.

    WFDB: exactly one .hea and one .dat with the same name. NumPy: one .npy of shape (samples, 12) in mV,
    with sampling_rate given. Nothing is kept if a check fails.
    """
    import wfdb

    from models.ecg.predict import EcgInputError, check_signal, read_ecg

    for name, content in files.items():
        _check_size(name, content)
    suffixes = sorted(Path(name).suffix.lower() for name in files)
    stems = {Path(name).stem for name in files}
    if suffixes == [".dat", ".hea"] and len(stems) == 1:
        kind = "wfdb"
        stem = stems.pop()
        if not stem.replace("_", "").replace("-", "").isalnum() or len(stem) > 64:
            raise InvalidInputError("the record name may only use letters, digits, - and _")
    elif suffixes == [".npy"]:
        kind = "npy"
        if sampling_rate is None:
            raise InvalidInputError("sampling_rate (Hz) is required for a .npy upload")
    else:
        raise InvalidInputError("upload one .hea and one .dat file of the same record, or one .npy file")

    upload_id = str(uuid.uuid4())
    target = folder / upload_id
    target.mkdir(parents=True)
    try:
        if kind == "wfdb":
            for name, content in files.items():
                (target / Path(name).name).write_bytes(content)
            try:
                header = wfdb.rdheader(str(target / stem))
            except Exception as exc:
                raise InvalidInputError(f"the .hea file is not a valid WFDB header: {exc}") from None
            wanted = {f"{stem}.dat"}
            if set(header.file_name or []) != wanted:
                raise InvalidInputError(f"the header must point to {stem}.dat, not {header.file_name}")
            signal, rate = read_ecg(target / stem)
            stored = target / stem
        else:
            (name, content), = files.items()
            path = target / "signal.npy"
            path.write_bytes(content)
            try:
                array = np.load(path, allow_pickle=False)  # never unpickle uploaded data
            except Exception as exc:
                raise InvalidInputError(f"not a readable .npy array: {exc}") from None
            signal, rate = check_signal(array, int(sampling_rate)), int(sampling_rate)
            stored = path
    except EcgInputError as exc:
        shutil.rmtree(target, ignore_errors=True)
        raise InvalidInputError(str(exc)) from None
    except Exception:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return upload_id, kind, stored, sorted(files), signal, rate


def record_upload(
    session: Session, folder: Path, upload_id: str, kind: str, stored: Path, names: list[str],
    files: dict[str, bytes], signal: np.ndarray, rate: int, patient: Patient | None, analysis: dict,
) -> EcgUpload:
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(files[name])
    row = EcgUpload(
        upload_id=upload_id, patient_id=None if patient is None else patient.id, file_format=kind,
        original_names=names, stored_path=str(stored.relative_to(folder.parent.parent)).replace("\\", "/"),
        sampling_rate=rate, samples=int(signal.shape[0]), leads=int(signal.shape[1]),
        size_bytes=sum(len(content) for content in files.values()), sha256=digest.hexdigest(), analysis=analysis,
    )
    session.add(row)
    session.flush()
    return row


def patient_external_id(session: Session, database_id: int | None) -> str | None:
    patient = None if database_id is None else session.get(Patient, database_id)
    return None if patient is None else patient.external_id


def get_upload(session: Session, upload_id: str) -> EcgUpload:
    found = session.scalar(select(EcgUpload).where(EcgUpload.upload_id == upload_id))
    if found is None:
        raise NotFoundError(f"no ECG upload {upload_id!r}")
    return found


# --- analytics -------------------------------------------------------------------------------------


def model_evaluation() -> dict:
    """Model cards and stored test metrics, exactly as the evaluation scripts wrote them."""
    result = {}
    for name in MODEL_CARDS:
        card, metrics = MODEL_CARDS[name], MODEL_METRICS[name]
        result[name] = {
            "card": json.loads(card.read_text(encoding="utf-8")) if card.exists() else None,
            "metrics": json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else None,
        }
    result["figures"] = sorted(name for name, file in FIGURES.items() if (EVALUATION_DIR / file).exists())
    return result


def figure_path(name: str) -> Path:
    if name not in FIGURES or not (EVALUATION_DIR / FIGURES[name]).exists():
        raise NotFoundError(f"no evaluation figure {name!r}")
    return EVALUATION_DIR / FIGURES[name]


def _count(session: Session, model) -> int:
    return session.scalar(select(func.count()).select_from(model))


def analytics(session: Session) -> dict:
    datasets = {
        key: {"name": name, "is_synthetic": synthetic, "patients": patients}
        for key, name, synthetic, patients in session.execute(
            select(Dataset.key, Dataset.name, Dataset.is_synthetic, func.count(Patient.id))
            .outerjoin(Patient).group_by(Dataset.id).order_by(Dataset.key))
    }
    disease = dict(session.execute(
        select(ClinicalRecord.has_disease, func.count()).group_by(ClinicalRecord.has_disease)).all())
    sites: dict[str, dict[str, int]] = {}
    for site, has_disease in session.execute(select(ClinicalRecord.site, ClinicalRecord.has_disease)):
        entry = sites.setdefault(site, {"records": 0, "with_disease": 0})
        entry["records"] += 1
        entry["with_disease"] += int(bool(has_disease))
    superclasses: Counter = Counter()
    without = 0
    for (classes,) in session.execute(select(EcgRecord.superclasses)):
        superclasses.update(classes)
        without += not classes
    cards = {}
    for name, path in MODEL_CARDS.items():
        if path.exists():
            card = json.loads(path.read_text(encoding="utf-8"))
            cards[name] = {"model": f"{card['model_name']} {card['model_version']}",
                           "trained_at": card.get("trained_at"), "test": card.get("test")}
    recent = [
        {"run_id": log.run_id, "query": log.query, "status": log.status, "agents": log.agents,
         "created_at": log.created_at}
        for log in agent_logs(session, 5)
    ]
    return {
        "datasets": datasets,
        "counts": {
            "clinical_records": _count(session, ClinicalRecord), "ecg_records": _count(session, EcgRecord),
            "app_measurements": _count(session, AppMeasurement),
            "risk_predictions": _count(session, CardiacRiskPrediction),
            "simulation_runs": _count(session, SimulationRun),
            "monitoring_events": _count(session, HealthMonitoringEvent),
            "agent_runs": _count(session, AgentExecutionLog), "ecg_uploads": _count(session, EcgUpload),
        },
        "class_balance": {
            HEART_DISEASE.key: {"with_disease": disease.get(True, 0), "without_disease": disease.get(False, 0),
                                "by_site": sites},
            PTBXL.key: {"superclasses": dict(sorted(superclasses.items())), "records_without_superclass": without},
        },
        "models": cards,
        "recent_agent_runs": recent,
    }
