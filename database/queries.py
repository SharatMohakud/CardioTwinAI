"""Read measured data from the database as pandas tables for analysis and features."""
from __future__ import annotations

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from data_engineering.sources import HEART_DISEASE, PTBXL
from database.models import ClinicalRecord, Dataset, EcgRecord, Patient

_NOT_NUMERIC = {"record_id", "site", "sex", "has_disease", "is_duplicate"}


def clinical_frame(session: Session) -> pd.DataFrame:
    """One row per UCI record, sorted by `record_id` (e.g. cleveland-0001).

    Measurements are floats with NaN for missing; yes/no measurements are 0.0 / 1.0.
    """
    columns = [
        column
        for column in ClinicalRecord.__table__.columns
        if column.name not in {"id", "patient_id"}
    ]
    query = (
        select(Patient.external_id.label("record_id"), Patient.sex, *columns)
        .join(ClinicalRecord, ClinicalRecord.patient_id == Patient.id)
        .join(Dataset, Dataset.id == Patient.dataset_id)
        .where(Dataset.key == HEART_DISEASE.key)
    )
    result = session.execute(query)
    data = pd.DataFrame(result.all(), columns=list(result.keys()))
    for column in data.columns.difference(list(_NOT_NUMERIC)):
        data[column] = data[column].astype("float64")
    # Database ids change on reload and row order is not guaranteed, so sort by the stable id.
    return data.sort_values("record_id", ignore_index=True)


def ecg_frame(session: Session) -> pd.DataFrame:
    """One row per PTB-XL record, sorted by `ecg_id`. `patient_id` is PTB-XL's own id."""
    query = (
        select(
            EcgRecord.external_id.label("ecg_id"),
            Patient.external_id.label("patient_id"),
            Patient.sex,
            EcgRecord.age,
            EcgRecord.age_over_89,
            EcgRecord.height_cm,
            EcgRecord.weight_kg,
            EcgRecord.scp_codes,
            EcgRecord.superclasses,
            EcgRecord.validated_by_human,
            EcgRecord.strat_fold,
            EcgRecord.path_100hz,
        )
        .join(Patient, EcgRecord.patient_id == Patient.id)
        .join(Dataset, Dataset.id == Patient.dataset_id)
        .where(Dataset.key == PTBXL.key)
    )
    result = session.execute(query)
    data = pd.DataFrame(result.all(), columns=list(result.keys()))
    data = data.astype(
        {"ecg_id": "int64", "patient_id": "int64", "height_cm": "float64", "weight_kg": "float64"}
    )
    return data.sort_values("ecg_id", ignore_index=True)
