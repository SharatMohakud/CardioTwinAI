"""Load cleaned dataset tables into the database.

Each load runs in the caller's transaction, so a failure leaves nothing half-loaded.
"""
from __future__ import annotations

from typing import Any

import pandas as pd
from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from data_engineering.sources import HEART_DISEASE, PTBXL, DatasetSource
from database.models import ClinicalRecord, Dataset, EcgRecord, Patient


class DatasetAlreadyLoadedError(RuntimeError):
    """The dataset is in the database already and `replace` was not requested."""


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Rows as plain Python values, with every kind of missing value as None."""
    columns = []
    for name in frame.columns:
        values = frame[name].astype(object)
        columns.append(values.where(frame[name].notna(), None).tolist())
    return [dict(zip(frame.columns, row)) for row in zip(*columns)]


def _create_dataset(
    session: Session, source: DatasetSource, replace: bool, is_synthetic: bool
) -> int:
    existing = session.scalar(select(Dataset.id).where(Dataset.key == source.key))
    if existing is not None:
        if not replace:
            raise DatasetAlreadyLoadedError(
                f"{source.key} is already loaded; use --replace to reload it"
            )
        session.execute(delete(Dataset).where(Dataset.id == existing))
    dataset = Dataset(
        key=source.key,
        name=source.name,
        version=source.version,
        licence=source.licence,
        homepage=source.homepage,
        is_synthetic=is_synthetic,
    )
    session.add(dataset)
    session.flush()
    return dataset.id


def _create_patients(session: Session, dataset_id: int, patients: pd.DataFrame) -> dict[str, int]:
    """Insert patients and return {external_id: database id}."""
    rows = [{"dataset_id": dataset_id, **row} for row in _records(patients)]
    session.execute(insert(Patient), rows)
    found = session.execute(
        select(Patient.external_id, Patient.id).where(Patient.dataset_id == dataset_id)
    )
    return {external_id: patient_id for external_id, patient_id in found}


def load_heart_disease(
    session: Session, data: pd.DataFrame, replace: bool = False, is_synthetic: bool = False
) -> int:
    """Insert the cleaned UCI table. Returns the number of clinical records."""
    dataset_id = _create_dataset(session, HEART_DISEASE, replace, is_synthetic)
    patients = pd.DataFrame(
        {"external_id": data["external_id"], "sex": data["sex"].map({1: "male", 0: "female"})}
    )
    patient_ids = _create_patients(session, dataset_id, patients)

    records = pd.DataFrame(
        {
            "patient_id": data["external_id"].map(patient_ids),
            "site": data["site"],
            "age": data["age"],
            "chest_pain_type": data["cp"],
            "resting_bp": data["trestbps"],
            "cholesterol": data["chol"],
            "fasting_blood_sugar_high": data["fbs"].astype("boolean"),
            "resting_ecg": data["restecg"],
            "max_heart_rate": data["thalach"],
            "exercise_angina": data["exang"].astype("boolean"),
            "st_depression": data["oldpeak"],
            "st_slope": data["slope"],
            "major_vessels": data["ca"],
            "thal": data["thal"],
            "diagnosis_num": data["num"],
            "has_disease": data["has_disease"],
            "is_duplicate": data["is_duplicate"],
        }
    )
    session.execute(insert(ClinicalRecord), _records(records))
    return len(records)


def load_ptbxl(
    session: Session, data: pd.DataFrame, replace: bool = False, is_synthetic: bool = False
) -> int:
    """Insert the cleaned PTB-XL metadata. Returns the number of ECG records."""
    dataset_id = _create_dataset(session, PTBXL, replace, is_synthetic)
    external_patient_id = data["patient_id"].astype(str)
    patients = pd.DataFrame(
        {"external_id": external_patient_id, "sex": data["sex"]}
    ).drop_duplicates("external_id")
    patient_ids = _create_patients(session, dataset_id, patients)

    records = pd.DataFrame(
        {
            "patient_id": external_patient_id.map(patient_ids),
            "external_id": data["ecg_id"].astype(str),
            "age": data["age"],
            "age_over_89": data["age_over_89"],
            "height_cm": data["height"],
            "weight_kg": data["weight"],
            "recorded_at": data["recorded_at"],
            "scp_codes": data["scp_codes"],
            "superclasses": data["superclasses"],
            "report": data["report"],
            "validated_by_human": data["validated_by_human"],
            "strat_fold": data["strat_fold"],
            "path_100hz": data["filename_lr"],
            "path_500hz": data["filename_hr"],
        }
    )
    session.execute(insert(EcgRecord), _records(records))
    return len(records)
