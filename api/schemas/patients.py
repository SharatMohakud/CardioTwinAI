"""Patients and measurements."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from digital_twin.simulator import ScenarioError, check_value
from digital_twin.state import APP_COLUMNS, HistoryEntry


class PatientOut(BaseModel):
    patient_id: str  # the dataset's own id, e.g. cleveland-0001, 9898 or app-000001
    dataset: str
    dataset_name: str
    source: Literal["dataset", "app"]  # app: entered through this API
    is_synthetic: bool
    sex: str
    records: int  # stored measurement records (clinical records, ECGs or app measurements)


class PatientPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PatientOut]


class PatientCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sex: Literal["male", "female"]
    is_synthetic: bool = Field(False, description="true for test or demo patients that are not real people")
    patient_id: str | None = Field(
        None, pattern=r"^[A-Za-z0-9_-]{3,40}$", description="optional; generated if left out"
    )


class PatientUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sex: Literal["male", "female"]


class MeasurementIn(BaseModel):
    """Values for an app patient. Every value is optional; ranges are those of the digital twin."""

    model_config = ConfigDict(extra="forbid")

    measured_at: datetime | None = Field(None, description="defaults to now (UTC)")
    note: str | None = Field(None, max_length=500)
    age: float | None = None
    chest_pain_type: int | None = Field(None, description="1 typical angina, 2 atypical, 3 non-anginal, 4 none")
    systolic_bp: float | None = None
    diastolic_bp: float | None = None
    cholesterol: float | None = None
    fasting_blood_sugar_high: bool | None = None
    fasting_glucose: float | None = None
    resting_ecg: int | None = Field(None, description="0 normal, 1 ST-T abnormality, 2 LV hypertrophy")
    max_heart_rate: float | None = Field(None, description="highest heart rate in an exercise test")
    exercise_angina: bool | None = None
    st_depression: float | None = None
    heart_rate: float | None = Field(None, description="resting heart rate")
    spo2: float | None = None
    height: float | None = None
    weight: float | None = None

    @field_validator(*APP_COLUMNS, mode="before")
    @classmethod
    def plausible(cls, value: Any, info) -> Any:
        if value is None:
            return value
        try:
            return check_value(info.field_name, value)
        except ScenarioError as exc:
            raise ValueError(str(exc)) from None

    @model_validator(mode="after")
    def at_least_one_value(self) -> MeasurementIn:
        if all(getattr(self, name) is None for name in APP_COLUMNS):
            raise ValueError("give at least one measurement value")
        return self

    def values(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in APP_COLUMNS}


class MeasurementOut(HistoryEntry):
    dataset: str
    source: Literal["measured"] = "measured"
