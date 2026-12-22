"""Six labelled SYNTHETIC demo patients for learning the dashboard.

They are invented, not real people. They go into the `app_synthetic` dataset (is_synthetic = true)
through the same service functions the API uses, so they get the same checks. They are never used to
train or evaluate a model: training reads only the UCI and PTB-XL datasets (database/queries.py).

Values are chosen inside the ranges the digital twin accepts and roughly follow everyday adult
reference ranges (blood pressure below 120/80 mmHg is normal and 140/90 or more is high; total
cholesterol below 200 mg/dL is desirable and 240 or more is high; resting heart rate 60-100 bpm;
SpO2 95-100 %). Each story is meant to be easy to recognise in the charts, not to be typical.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from api.schemas.patients import MeasurementIn, PatientCreate
from api.services import add_measurement, create_patient
from database.models import (
    AgentExecutionLog,
    AppMeasurement,
    CardiacRiskPrediction,
    Dataset,
    DigitalTwinState,
    EcgUpload,
    HealthMonitoringEvent,
    Patient,
    SimulationRun,
)

DATASET = "app_synthetic"
NOTE = "SYNTHETIC demo patient (invented values, not a real person)."


@dataclass(frozen=True)
class DemoPatient:
    patient_id: str
    sex: str
    story: str
    visits: list[dict[str, Any]] = field(default_factory=list)  # each: measured_at + values


def _visit(day: str, **values: Any) -> dict[str, Any]:
    return {"measured_at": datetime.fromisoformat(day).replace(hour=9, tzinfo=UTC), **values}


def _series(days: list[str], fixed: dict[str, Any], **changing: list[Any]) -> list[dict[str, Any]]:
    """Visits where some values change from visit to visit and the rest stay the same."""
    return [_visit(day, **fixed, **{name: values[i] for name, values in changing.items()})
            for i, day in enumerate(days)]


MONTHLY = ["2026-07-15", "2026-08-15", "2026-09-15", "2026-10-15", "2026-11-15", "2026-12-15"]

DEMO_PATIENTS: list[DemoPatient] = [
    DemoPatient(
        "DEMO-01", "female",
        "Healthy young adult: normal blood pressure and cholesterol, no chest pain, good exercise test. "
        "Expect a low predicted risk and no monitoring warnings.",
        _series(["2026-09-10", "2026-12-10"],
                {"age": 28, "chest_pain_type": 4, "diastolic_bp": 72, "fasting_blood_sugar_high": False,
                 "resting_ecg": 0, "max_heart_rate": 188, "exercise_angina": False, "st_depression": 0.0,
                 "spo2": 99, "height": 165},
                systolic_bp=[114, 112], cholesterol=[178, 172], heart_rate=[66, 64], weight=[60, 60]),
    ),
    DemoPatient(
        "DEMO-02", "male",
        "High blood pressure: about 165/100 mmHg at every visit, otherwise fairly ordinary. "
        "Expect blood-pressure warnings in monitoring and a what-if where lowering it lowers the risk.",
        _series(["2026-10-01", "2026-11-01", "2026-12-01"],
                {"age": 52, "chest_pain_type": 3, "fasting_blood_sugar_high": False, "resting_ecg": 0,
                 "max_heart_rate": 150, "exercise_angina": False, "st_depression": 0.8, "spo2": 97,
                 "height": 175},
                systolic_bp=[162, 168, 165], diastolic_bp=[100, 104, 102], cholesterol=[228, 232, 230],
                heart_rate=[82, 84, 80], weight=[92, 92, 93]),
    ),
    DemoPatient(
        "DEMO-03", "male",
        "High-risk profile: no chest pain at rest, but chest pain during the exercise test (exercise "
        "angina), a large ST depression, a low peak heart rate, high cholesterol and high blood sugar. "
        "Expect a high predicted risk with these factors at the top.",
        _series(["2026-11-20", "2026-12-18"],
                {"age": 63, "chest_pain_type": 4, "fasting_blood_sugar_high": True, "resting_ecg": 1,
                 "exercise_angina": True, "spo2": 95, "height": 172},
                systolic_bp=[148, 152], diastolic_bp=[90, 92], cholesterol=[286, 294], max_heart_rate=[118, 112],
                st_depression=[2.6, 3.0], heart_rate=[88, 90], weight=[86, 87]),
    ),
    DemoPatient(
        "DEMO-04", "female",
        "Improving over six months: blood pressure, cholesterol and weight fall, the exercise test gets "
        "better and exercise angina goes away. Expect falling lines in the history charts.",
        _series(MONTHLY,
                {"age": 58, "chest_pain_type": 3, "fasting_blood_sugar_high": False, "resting_ecg": 0,
                 "spo2": 97, "height": 162},
                systolic_bp=[164, 156, 148, 140, 132, 126], diastolic_bp=[98, 94, 90, 86, 82, 78],
                cholesterol=[268, 254, 240, 226, 212, 198], max_heart_rate=[126, 132, 138, 144, 149, 154],
                st_depression=[1.8, 1.5, 1.2, 0.9, 0.6, 0.4],
                exercise_angina=[True, True, False, False, False, False],
                heart_rate=[92, 88, 84, 80, 76, 72], weight=[88, 86, 84, 82, 81, 80]),
    ),
    DemoPatient(
        "DEMO-05", "male",
        "Worsening over six months: blood pressure and cholesterol rise, the exercise test gets worse, "
        "exercise angina appears and SpO2 drifts down. Expect rising lines and more monitoring warnings.",
        _series(MONTHLY,
                {"age": 55, "chest_pain_type": 2, "fasting_blood_sugar_high": False, "resting_ecg": 0,
                 "height": 178},
                systolic_bp=[126, 134, 142, 150, 158, 166], diastolic_bp=[80, 84, 88, 92, 96, 100],
                cholesterol=[204, 220, 236, 252, 266, 280], max_heart_rate=[162, 154, 146, 138, 130, 122],
                st_depression=[0.2, 0.6, 1.0, 1.5, 2.0, 2.4],
                exercise_angina=[False, False, False, False, True, True],
                heart_rate=[70, 74, 79, 84, 89, 94], spo2=[98, 97, 96, 95, 94, 93],
                weight=[84, 85, 87, 88, 90, 91]),
    ),
    DemoPatient(
        "DEMO-06", "female",
        "Missing values: only age, chest pain type, blood pressure, resting heart rate and weight were "
        "recorded; there was no exercise test and no cholesterol or blood sugar test. Expect 'imputed' risk "
        "inputs (filled with a typical training value) and many 'unavailable' values.",
        [_visit("2026-12-05", age=47, chest_pain_type=3, systolic_bp=138, diastolic_bp=86, heart_rate=76,
                weight=70)],
    ),
]

DEMO_IDS = [demo.patient_id for demo in DEMO_PATIENTS]


def _demo_rows(session: Session) -> list[Patient]:
    return list(session.scalars(
        select(Patient).join(Dataset).where(Dataset.key == DATASET, Patient.external_id.in_(DEMO_IDS))
    ))


def seed(session: Session) -> dict[str, int]:
    """Create the demo patients and their visits. Safe to run again: existing visits are not repeated.

    Returns the number of visits added per patient. Refuses to touch an id that belongs to another dataset.
    """
    added: dict[str, int] = {}
    for demo in DEMO_PATIENTS:
        patient = session.scalar(select(Patient).where(Patient.external_id == demo.patient_id))
        if patient is None:
            patient = create_patient(session, PatientCreate(sex=demo.sex, is_synthetic=True,
                                                            patient_id=demo.patient_id))
        elif patient.dataset.key != DATASET:
            raise ValueError(f"{demo.patient_id} already exists in {patient.dataset.key}; not changing it")
        done = {_utc(m.measured_at) for m in patient.app_measurements}
        added[demo.patient_id] = 0
        for visit in demo.visits:
            if visit["measured_at"] in done:
                continue
            add_measurement(session, demo.patient_id, MeasurementIn(note=NOTE, **visit))
            added[demo.patient_id] += 1
    return added


def remove(session: Session) -> int:
    """Delete only the demo patients and what was stored about them. Returns how many were removed.

    Agent logs and ECG uploads that mention them are kept, with the patient link cleared, as for any
    deleted patient.
    """
    ids = [patient.id for patient in _demo_rows(session)]
    if not ids:
        return 0
    states = select(DigitalTwinState.id).where(DigitalTwinState.patient_id.in_(ids))
    session.execute(delete(HealthMonitoringEvent).where(HealthMonitoringEvent.patient_id.in_(ids)))
    session.execute(delete(CardiacRiskPrediction).where(CardiacRiskPrediction.patient_id.in_(ids)))
    session.execute(delete(SimulationRun).where(SimulationRun.patient_id.in_(ids)))
    session.execute(delete(CardiacRiskPrediction).where(CardiacRiskPrediction.twin_state_id.in_(states)))
    session.execute(delete(DigitalTwinState).where(DigitalTwinState.patient_id.in_(ids)))
    session.execute(delete(AppMeasurement).where(AppMeasurement.patient_id.in_(ids)))
    session.execute(update(AgentExecutionLog).where(AgentExecutionLog.patient_id.in_(ids)).values(patient_id=None))
    session.execute(update(EcgUpload).where(EcgUpload.patient_id.in_(ids)).values(patient_id=None))
    session.execute(delete(Patient).where(Patient.id.in_(ids)))
    session.expire_all()
    return len(ids)


def _utc(value: datetime) -> datetime:
    return value if value.tzinfo else value.replace(tzinfo=UTC)
