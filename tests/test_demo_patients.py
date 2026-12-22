"""The labelled synthetic demo patients: seeding, running it twice, removal, and that they stay out of training."""
from __future__ import annotations

from datetime import UTC, datetime

import pytest
from sqlalchemy import func, select

from api.demo_patients import DATASET, DEMO_IDS, DEMO_PATIENTS, NOTE, remove, seed
from api.schemas.patients import MeasurementIn
from database.models import (
    AgentExecutionLog,
    AppMeasurement,
    ClinicalRecord,
    Dataset,
    DigitalTwinState,
    EcgRecord,
    HealthMonitoringEvent,
    Patient,
    SimulationRun,
)
from database.queries import clinical_frame, ecg_frame
from database.session import session_scope
from tests.test_api import KEY, client, count, engine, offline, synthetic_bundle  # noqa: F401


def demo_count(engine) -> int:
    with session_scope(engine) as session:
        return session.scalar(select(func.count()).select_from(Patient).join(Dataset)
                              .where(Dataset.key == DATASET, Patient.external_id.in_(DEMO_IDS)))


def test_definitions_are_valid_and_labelled() -> None:
    assert DEMO_IDS == [f"DEMO-0{i}" for i in range(1, 7)]
    for demo in DEMO_PATIENTS:
        assert demo.story and demo.visits
        dates = [visit["measured_at"] for visit in demo.visits]
        assert dates == sorted(dates) and len(set(dates)) == len(dates)
        assert all(date < datetime(2027, 1, 1, tzinfo=UTC) for date in dates)
        for visit in demo.visits:
            MeasurementIn(note=NOTE, **visit)  # the same range checks as the API
    trend = {d.patient_id: [v["systolic_bp"] for v in d.visits] for d in DEMO_PATIENTS}
    assert trend["DEMO-04"] == sorted(trend["DEMO-04"], reverse=True)  # improving
    assert trend["DEMO-05"] == sorted(trend["DEMO-05"])  # worsening
    missing = DEMO_PATIENTS[5].visits[0]  # the one with missing values still has the required risk inputs
    assert "cholesterol" not in missing and "max_heart_rate" not in missing
    assert {"age", "chest_pain_type"} <= set(missing)


def test_seed_is_idempotent_and_synthetic(client, engine) -> None:
    before = {model: count(engine, model) for model in (ClinicalRecord, EcgRecord)}
    with session_scope(engine) as session:
        added = seed(session)
    assert added == {d.patient_id: len(d.visits) for d in DEMO_PATIENTS}
    with session_scope(engine) as session:
        assert seed(session) == dict.fromkeys(DEMO_IDS, 0)  # second run adds nothing
    assert demo_count(engine) == 6
    assert count(engine, AppMeasurement) == sum(len(d.visits) for d in DEMO_PATIENTS)
    assert {model: count(engine, model) for model in (ClinicalRecord, EcgRecord)} == before

    listing = client.get("/patients", headers=KEY, params={"search": "DEMO", "limit": 20}).json()
    assert [p["patient_id"] for p in listing["items"]] == DEMO_IDS
    assert all(p["is_synthetic"] and p["dataset"] == DATASET for p in listing["items"])
    history = client.get("/patients/DEMO-04/measurements", headers=KEY).json()
    assert [h["values"]["systolic_bp"] for h in history] == [164, 156, 148, 140, 132, 126]


def test_seed_completes_a_partial_run(engine) -> None:
    with session_scope(engine) as session:
        seed(session)
    with session_scope(engine) as session:  # lose two visits of DEMO-05
        patient = session.scalar(select(Patient).where(Patient.external_id == "DEMO-05"))
        for row in sorted(patient.app_measurements, key=lambda m: m.id)[-2:]:
            session.delete(row)
    with session_scope(engine) as session:
        assert seed(session)["DEMO-05"] == 2


def test_demo_patients_are_not_training_data(engine) -> None:
    with session_scope(engine) as session:
        seed(session)
    with session_scope(engine) as session:
        clinical, ecg = clinical_frame(session), ecg_frame(session)
    assert len(clinical) > 0 and not any(str(pid).startswith("DEMO") for pid in clinical["record_id"])
    assert len(ecg) > 0 and not any(str(pid).startswith("DEMO") for pid in ecg["patient_id"])


def test_remove_deletes_only_demo_patients(client, engine) -> None:
    other = client.post("/patients", headers=KEY, json={"sex": "male", "is_synthetic": True}).json()["patient_id"]
    client.post(f"/patients/{other}/measurements", headers=KEY, json={"systolic_bp": 130})
    with session_scope(engine) as session:
        seed(session)
    # store results about a demo patient: a saved what-if run, monitoring events, an agent question
    assert client.post("/patients/DEMO-02/simulations", headers=KEY,
                       json={"changes": {"systolic_bp": 130}, "save": True}).status_code == 201
    assert client.post("/patients/DEMO-05/monitoring", headers=KEY, params={"save": True}).status_code == 200
    assert client.post("/agent/query", headers=KEY,
                       json={"query": "Analyze the cardiac risk of this patient", "patient_id": "DEMO-03",
                             "dataset": DATASET}).status_code == 200
    before = {model: count(engine, model) for model in (ClinicalRecord, EcgRecord)}
    assert count(engine, SimulationRun) == 1 and count(engine, HealthMonitoringEvent) > 0

    with session_scope(engine) as session:
        assert remove(session) == 6
    with session_scope(engine) as session:
        assert remove(session) == 0  # nothing left to remove

    assert demo_count(engine) == 0
    assert {model: count(engine, model) for model in (ClinicalRecord, EcgRecord)} == before
    assert count(engine, SimulationRun) == 0 and count(engine, DigitalTwinState) == 0
    assert count(engine, HealthMonitoringEvent) == 0
    assert count(engine, AppMeasurement) == 1  # the other test patient's
    assert client.get(f"/patients/{other}", headers=KEY).status_code == 200
    with session_scope(engine) as session:  # the agent log stays, without the patient link
        assert session.scalar(select(AgentExecutionLog.patient_id)) is None
    new = client.post("/patients", headers=KEY, json={"sex": "female", "is_synthetic": True}).json()
    assert new["patient_id"] != other  # generated ids do not collide after a removal


def test_seed_refuses_an_id_in_another_dataset(client, engine) -> None:
    response = client.post("/patients", headers=KEY, json={"sex": "female", "patient_id": "DEMO-01"})
    assert response.status_code == 201 and response.json()["dataset"] == "app"
    with session_scope(engine) as session, pytest.raises(ValueError, match="DEMO-01 already exists in app"):
        seed(session)
    with session_scope(engine) as session:
        assert remove(session) == 0  # the real app patient called DEMO-01 is not a demo patient
    assert client.get("/patients/DEMO-01", headers=KEY).status_code == 200
