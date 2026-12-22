"""Patients and measurements. Dataset patients are read-only; app patients can be created and changed."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Query, status
from sqlalchemy.orm import Session

from api import services
from api.deps import SessionDep
from api.schemas.patients import MeasurementIn, MeasurementOut, PatientCreate, PatientOut, PatientPage, PatientUpdate
from digital_twin.state import NoMeasurementsError, build_twin

router = APIRouter(prefix="/patients", tags=["patients"])


@router.get("", response_model=PatientPage, summary="List patients with filters and pagination")
def list_patients(
    session: Session = SessionDep,
    dataset: str | None = Query(None, description="heart_disease, ptbxl, app or app_synthetic"),
    sex: Literal["male", "female"] | None = None,
    search: str | None = Query(None, max_length=40, description="patient id starts with"),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> PatientPage:
    total, found = services.list_patients(session, dataset, sex, search, limit, offset)
    return PatientPage(total=total, limit=limit, offset=offset, items=[services.patient_out(p) for p in found])


@router.post("", response_model=PatientOut, status_code=status.HTTP_201_CREATED,
             summary="Create an app patient (source 'app')")
def create_patient(request: PatientCreate, session: Session = SessionDep) -> PatientOut:
    return services.patient_out(services.create_patient(session, request))


@router.get("/{patient_id}", response_model=PatientOut, summary="One patient")
def get_patient(patient_id: str, dataset: str | None = None, session: Session = SessionDep) -> PatientOut:
    return services.patient_out(services.get_patient(session, patient_id, dataset))


@router.patch("/{patient_id}", response_model=PatientOut, summary="Change an app patient")
def update_patient(patient_id: str, request: PatientUpdate, session: Session = SessionDep) -> PatientOut:
    return services.patient_out(services.update_patient(session, patient_id, request.sex))


@router.get("/{patient_id}/measurements", response_model=list[MeasurementOut],
            summary="Stored measurement history, oldest first")
def list_measurements(patient_id: str, dataset: str | None = None, session: Session = SessionDep) -> list[MeasurementOut]:
    patient = services.get_patient(session, patient_id, dataset)
    try:
        twin = build_twin(session, patient_id, patient.dataset.key, use_ecg_model=False, with_risk=False)
    except NoMeasurementsError:
        return []
    return [MeasurementOut(**entry.model_dump(), dataset=twin.dataset) for entry in twin.history]


@router.post("/{patient_id}/measurements", response_model=MeasurementOut, status_code=status.HTTP_201_CREATED,
             summary="Add a measurement (app patients only)")
def add_measurement(patient_id: str, request: MeasurementIn, session: Session = SessionDep) -> MeasurementOut:
    row = services.add_measurement(session, patient_id, request)
    twin = build_twin(session, patient_id, row.patient.dataset.key, use_ecg_model=False, with_risk=False)
    entry = next(e for e in twin.history if e.record_id == f"measurement {row.id}")
    return MeasurementOut(**entry.model_dump(), dataset=twin.dataset)
