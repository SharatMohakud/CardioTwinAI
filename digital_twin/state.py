"""The digital twin: what is known about one patient, with the origin of every value.

A twin belongs to ONE patient of ONE dataset. UCI Heart Disease and PTB-XL have different
people, so their records are never combined into one twin.

Every value is a `Parameter` with a `source`:
- measured: read from a stored measurement (ECG heart rate and HRV are calculated from the stored signal)
- predicted: the output of a model (cardiac risk, ECG classes)
- simulated: a what-if value set by the user, or a prediction made from such values
- imputed: not measured; the risk model fills in this typical value from its training data
- unavailable: the dataset does not record it, so there is no value. Nothing is invented.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from data_engineering.heart_disease import PLAUSIBLE_RANGES
from data_engineering.ptbxl import SUPERCLASSES
from data_engineering.sources import HEART_DISEASE, PTBXL
from database.models import Dataset, EcgRecord, Patient
from models.cardiac_risk.predict import (
    MODEL_PATH,
    ModelNotTrainedError,
    RiskInputError,
    RiskResult,
    load_model,
    predict_risk,
)

logger = logging.getLogger("cardiotwin.twin")

Source = Literal["measured", "predicted", "simulated", "imputed", "unavailable"]
Value = bool | int | float | str | None


@dataclass(frozen=True)
class ParameterInfo:
    """What a parameter means and which values are plausible."""

    unit: str | None
    description: str
    kind: Literal["number", "yes/no", "code", "text"]
    valid: tuple[float, float] | tuple[int, ...] | None = None  # range for numbers, codes for codes
    risk_feature: str | None = None  # name in predict_risk, if the risk model uses it
    changeable: bool = True  # may a what-if scenario set it?


def _range(column: str) -> tuple[float, float]:
    return PLAUSIBLE_RANGES[column]


PARAMETERS: dict[str, ParameterInfo] = {
    "age": ParameterInfo("years", "age", "number", _range("age"), "age"),
    "sex": ParameterInfo(None, "sex", "text", None, "sex", changeable=False),
    "chest_pain_type": ParameterInfo(
        None, "1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 no symptoms",
        "code", (1, 2, 3, 4), "chest_pain_type",
    ),
    "systolic_bp": ParameterInfo(
        "mmHg", "resting blood pressure (UCI records one value; taken as systolic)",
        "number", _range("trestbps"), "resting_bp",
    ),
    "diastolic_bp": ParameterInfo("mmHg", "resting diastolic blood pressure", "number", (30, 150)),
    "cholesterol": ParameterInfo("mg/dL", "serum cholesterol", "number", _range("chol"), "cholesterol"),
    "fasting_blood_sugar_high": ParameterInfo(
        None, "fasting blood sugar above 120 mg/dL", "yes/no", None, "fasting_blood_sugar_high"
    ),
    "fasting_glucose": ParameterInfo("mg/dL", "fasting blood glucose value", "number", (40, 600)),
    "resting_ecg": ParameterInfo(
        None, "0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy",
        "code", (0, 1, 2), "resting_ecg",
    ),
    "max_heart_rate": ParameterInfo(
        "bpm", "highest heart rate in the exercise test", "number", _range("thalach"), "max_heart_rate"
    ),
    "exercise_angina": ParameterInfo(None, "chest pain during exercise", "yes/no", None, "exercise_angina"),
    "st_depression": ParameterInfo(
        "mm", "ST depression in exercise compared with rest", "number", _range("oldpeak"), "st_depression"
    ),
    "st_slope": ParameterInfo(None, "1 up, 2 flat, 3 down", "code", (1, 2, 3)),
    "major_vessels": ParameterInfo(None, "vessels coloured by fluoroscopy", "code", (0, 1, 2, 3)),
    "thal": ParameterInfo(None, "3 normal, 6 fixed defect, 7 reversible defect", "code", (3, 6, 7)),
    "heart_rate": ParameterInfo("bpm", "resting heart rate", "number", (20, 250)),
    "hrv_sdnn": ParameterInfo("ms", "heart rate variability, SDNN, from 10 s", "number", (0, 500)),
    "hrv_rmssd": ParameterInfo("ms", "heart rate variability, RMSSD, from 10 s", "number", (0, 500)),
    "ecg_quality": ParameterInfo(None, "ECG signal quality: ok, or the problems found", "text", None,
                                 changeable=False),
    "spo2": ParameterInfo("%", "blood oxygen saturation", "number", (50, 100)),
    "height": ParameterInfo("cm", "height", "number", (50, 250)),
    "weight": ParameterInfo("kg", "weight", "number", (20, 300)),
    "cardiac_risk": ParameterInfo(
        "probability", "predicted probability of heart disease (Phase 4 model)", "number", (0, 1),
        changeable=False,
    ),
    **{
        f"ecg_{name.lower()}": ParameterInfo(
            "probability", f"ECG model probability of {name} (Phase 5 model)", "number", (0, 1),
            changeable=False,
        )
        for name in SUPERCLASSES
    },
}

# UCI column for each twin parameter it records.
UCI_COLUMNS = {
    "age": "age", "chest_pain_type": "chest_pain_type", "systolic_bp": "resting_bp",
    "cholesterol": "cholesterol", "fasting_blood_sugar_high": "fasting_blood_sugar_high",
    "resting_ecg": "resting_ecg", "max_heart_rate": "max_heart_rate",
    "exercise_angina": "exercise_angina", "st_depression": "st_depression", "st_slope": "st_slope",
    "major_vessels": "major_vessels", "thal": "thal",
}
PTBXL_COLUMNS = {"age": "age", "height": "height_cm", "weight": "weight_kg"}
# Measurements entered through the API (app_measurements columns have the parameter names).
APP_COLUMNS = [
    "age", "chest_pain_type", "systolic_bp", "diastolic_bp", "cholesterol", "fasting_blood_sugar_high",
    "fasting_glucose", "resting_ecg", "max_heart_rate", "exercise_angina", "st_depression",
    "heart_rate", "spo2", "height", "weight",
]
APP_DATASETS = {"app": "App-entered patients", "app_synthetic": "App-entered SYNTHETIC test patients"}
RISK_DATASETS = {HEART_DISEASE.key, *APP_DATASETS}
ECG_DERIVED = {"heart_rate": "heart_rate_bpm", "hrv_sdnn": "sdnn_ms", "hrv_rmssd": "rmssd_ms"}

NOT_IN_DATASET = {
    HEART_DISEASE.key: "UCI Heart Disease does not record this.",
    PTBXL.key: "PTB-XL does not record this.",
}


class TwinError(LookupError):
    """The patient cannot be found or is ambiguous."""


class NoMeasurementsError(TwinError):
    """The patient exists but has no stored measurements yet (e.g. a new app patient)."""


class Parameter(BaseModel):
    """One value of the twin and where it came from."""

    model_config = ConfigDict(frozen=True)

    value: Value
    unit: str | None
    source: Source
    source_dataset: str | None  # dataset of a measurement, or the model for a prediction
    timestamp: datetime | None  # when it was measured; None if the dataset has no dates
    note: str | None = None

    @model_validator(mode="after")
    def _value_matches_source(self) -> Parameter:
        if (self.source == "unavailable") != (self.value is None):
            raise ValueError("a value is required unless the source is 'unavailable'")
        return self


class HistoryEntry(BaseModel):
    """One stored measurement record of the patient, oldest first in `TwinState.history`."""

    record_id: str
    recorded_at: datetime | None
    values: dict[str, Value]


class TwinState(BaseModel):
    model_config = ConfigDict(frozen=True)

    patient_id: str  # the dataset's own id, e.g. cleveland-0001 or 15709
    dataset: str
    dataset_name: str
    is_synthetic: bool
    kind: Literal["baseline", "scenario"]
    built_at: datetime
    latest_record: str
    parameters: dict[str, Parameter]
    history: list[HistoryEntry]
    database_patient_id: int

    def value(self, name: str) -> Value:
        return self.parameters[name].value

    def risk_features(self) -> dict[str, Any]:
        """Input for predict_risk. Imputed and unavailable values are left out, so the model fills them."""
        features = {}
        for name, info in PARAMETERS.items():
            parameter = self.parameters.get(name)
            if info.risk_feature and parameter and parameter.source in ("measured", "simulated"):
                features[info.risk_feature] = parameter.value
        return features


def _clean(value: Any) -> Value:
    """Database and pandas values as plain Python values; missing becomes None."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def _unavailable(name: str, note: str) -> Parameter:
    return Parameter(value=None, unit=PARAMETERS[name].unit, source="unavailable",
                     source_dataset=None, timestamp=None, note=note)


def _find_patient(session: Session, patient_id: str, dataset: str | None) -> Patient:
    query = select(Patient).join(Dataset).where(Patient.external_id == str(patient_id))
    if dataset:
        query = query.where(Dataset.key == dataset)
    found = session.scalars(query).all()
    if not found:
        raise TwinError(f"no patient {patient_id!r}" + (f" in {dataset}" if dataset else ""))
    if len(found) > 1:
        raise TwinError(f"{patient_id!r} exists in several datasets; choose one with dataset=")
    return found[0]


def model_imputed_values(model_path: Path = MODEL_PATH) -> dict[str, Value]:
    """The values the risk model fills in for missing inputs (medians and most frequent values)."""
    columns = load_model(model_path)["pipeline"].named_steps["preprocess"].named_steps["features"]
    values = {}
    for group, _, names in columns.transformers_:
        if group in ("numeric", "categorical"):
            imputer = columns.named_transformers_[group].named_steps["impute"]
            values.update(dict(zip(names, imputer.statistics_, strict=True)))
    return {name: _clean(value) for name, value in values.items()}


def _risk_parameter(result: RiskResult | None, source: Source, reason: str | None) -> Parameter:
    if result is None:
        return _unavailable("cardiac_risk", reason or "No risk prediction.")
    return Parameter(
        value=result.probability, unit="probability", source=source,
        source_dataset=f"{result.model_name} {result.model_version}", timestamp=None,
        note="Model output, not a measurement." if source == "predicted"
        else "Model output for what-if values, not a measurement.",
    )


def risk_of(state: TwinState, model_path: Path = MODEL_PATH) -> tuple[RiskResult | None, str | None]:
    """Predicted risk of a twin, or None and the reason it cannot be predicted."""
    if state.dataset not in RISK_DATASETS:
        return None, "The risk model needs chest pain type and exercise test values, which this dataset does not record."
    try:
        return predict_risk(state.risk_features(), model_path), None
    except ModelNotTrainedError as exc:
        return None, str(exc)
    except RiskInputError as exc:
        return None, f"Cannot predict: {exc}"


def _utc(moment: datetime) -> datetime:
    """Stored times are UTC; SQLite returns them without a time zone, PostgreSQL with one."""
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _clinical_parameters(
    values: dict[str, Value], dataset: str, model_path: Path, timestamp: datetime | None, note: str | None
) -> dict[str, Parameter]:
    """Measured values of the latest record; missing risk inputs show the value the model fills in."""
    try:
        filled = model_imputed_values(model_path)
    except ModelNotTrainedError:
        filled = {}
    parameters = {}
    for name, value in values.items():
        info = PARAMETERS[name]
        if value is not None:
            if info.kind == "yes/no":
                value = bool(value)
            parameters[name] = Parameter(value=value, unit=info.unit, source="measured",
                                         source_dataset=dataset, timestamp=timestamp, note=note)
        elif info.risk_feature in filled:
            fill = filled[info.risk_feature]
            if info.kind == "yes/no":
                fill = bool(fill)
            parameters[name] = Parameter(
                value=fill, unit=info.unit, source="imputed", source_dataset=None, timestamp=None,
                note="Missing in this record; the risk model uses this typical training value.",
            )
        else:
            parameters[name] = _unavailable(name, "Missing in this record.")
    return parameters


def _ecg_parameters(record: EcgRecord, dataset: str, use_ecg_model: bool) -> dict[str, Parameter]:
    """Heart rate and HRV calculated from the stored signal, and the ECG model's class probabilities."""
    if not use_ecg_model:
        reason = "ECG analysis was not requested."
        return {name: _unavailable(name, reason) for name in _ecg_outputs()}
    try:
        from models.ecg.predict import analyze_ecg  # loads torch only when needed

        result = analyze_ecg(int(record.external_id))
    except (ImportError, ModelNotTrainedError, ValueError) as exc:  # EcgInputError is a ValueError
        reason = f"ECG analysis not possible: {exc}"
        return {name: _unavailable(name, reason) for name in _ecg_outputs()}

    parameters = {}
    measured = {"heart_rate_bpm": result.heart_rate_bpm, "sdnn_ms": result.hrv.sdnn_ms,
                "rmssd_ms": result.hrv.rmssd_ms}
    quality = "signal quality ok" if result.quality.status == "ok" else (
        "signal quality poor: " + ", ".join(result.quality.issues))
    for name, key in ECG_DERIVED.items():
        value = measured[key]
        if value is None:
            parameters[name] = _unavailable(name, "Too few heartbeats found in the ECG.")
        else:
            parameters[name] = Parameter(
                value=value, unit=PARAMETERS[name].unit, source="measured", source_dataset=dataset,
                timestamp=record.recorded_at,
                note=f"Calculated from ECG {record.external_id} (10 s); {quality}.",
            )
    parameters["ecg_quality"] = Parameter(
        value="ok" if result.quality.status == "ok" else "poor: " + ", ".join(result.quality.issues),
        unit=None, source="measured", source_dataset=dataset, timestamp=record.recorded_at,
        note=f"Checked on ECG {record.external_id}.",
    )
    for name, probability in result.probabilities.items():
        parameters[f"ecg_{name.lower()}"] = Parameter(
            value=probability, unit="probability", source="predicted",
            source_dataset=f"{result.model_name} {result.model_version}", timestamp=record.recorded_at,
            note=f"ECG model output for ECG {record.external_id}, not a diagnosis.",
        )
    return parameters


def _ecg_names() -> list[str]:
    return [f"ecg_{name.lower()}" for name in SUPERCLASSES]


def _ecg_outputs() -> list[str]:
    return [*ECG_DERIVED, "ecg_quality", *_ecg_names()]


def build_twin(
    session: Session,
    patient_id: str,
    dataset: str | None = None,
    model_path: Path = MODEL_PATH,
    use_ecg_model: bool = True,
    with_risk: bool = True,
) -> TwinState:
    """Baseline twin from the patient's latest stored measurements. Reads only; changes nothing."""
    patient = _find_patient(session, patient_id, dataset)
    source = patient.dataset
    key = source.key
    parameters: dict[str, Parameter] = {
        "sex": Parameter(value=patient.sex, unit=None, source="measured", source_dataset=key, timestamp=None)
    }
    history: list[HistoryEntry] = []

    if patient.clinical_records:
        # UCI has no dates, so the order of loading stands in for time.
        records = sorted(patient.clinical_records, key=lambda record: record.id)
        for number, record in enumerate(records, start=1):
            history.append(HistoryEntry(
                record_id=f"{patient.external_id} record {number}", recorded_at=None,
                values={name: _clean(getattr(record, column)) for name, column in UCI_COLUMNS.items()},
            ))
        parameters.update(_clinical_parameters(history[-1].values, key, model_path, None,
                                               "UCI Heart Disease has no dates."))
        latest_record = history[-1].record_id
        for name in _ecg_outputs():
            parameters[name] = _unavailable(name, "No ECG signal is stored for UCI patients.")
        for name in ("diastolic_bp", "fasting_glucose", "spo2", "height", "weight"):
            parameters[name] = _unavailable(name, NOT_IN_DATASET[key])
    elif patient.app_measurements:
        records = sorted(patient.app_measurements, key=lambda record: (_utc(record.measured_at), record.id))
        for record in records:
            history.append(HistoryEntry(
                record_id=f"measurement {record.id}", recorded_at=_utc(record.measured_at),
                values={name: _clean(getattr(record, name)) for name in APP_COLUMNS},
            ))
        latest = records[-1]
        latest_record = history[-1].record_id
        parameters.update(_clinical_parameters(history[-1].values, key, model_path, _utc(latest.measured_at),
                                               "Entered through the app."))
        for name in PARAMETERS:
            if name not in parameters and name != "cardiac_risk":
                parameters[name] = _unavailable(name, "Not entered for this patient.")
    elif patient.ecg_records:
        records = sorted(patient.ecg_records, key=lambda record: (record.recorded_at, record.id))
        for record in records:
            history.append(HistoryEntry(
                record_id=record.external_id, recorded_at=record.recorded_at,
                values={name: _clean(getattr(record, column)) for name, column in PTBXL_COLUMNS.items()},
            ))
        latest = records[-1]
        latest_record = latest.external_id
        dates = "PTB-XL dates are shifted for privacy; only their order is real."
        for name, column in PTBXL_COLUMNS.items():
            value = _clean(getattr(latest, column))
            if value is None:
                parameters[name] = _unavailable(name, "Missing in this record.")
            else:
                note = dates + (" Ages above 89 are stored as 90." if name == "age" and latest.age_over_89 else "")
                parameters[name] = Parameter(value=value, unit=PARAMETERS[name].unit, source="measured",
                                             source_dataset=key, timestamp=latest.recorded_at, note=note)
        parameters.update(_ecg_parameters(latest, key, use_ecg_model))
        for name in PARAMETERS:
            if name not in parameters and name != "cardiac_risk":
                parameters[name] = _unavailable(name, NOT_IN_DATASET[key])
    else:
        raise NoMeasurementsError(f"patient {patient_id!r} has no stored measurements yet")

    state = TwinState(
        patient_id=patient.external_id, dataset=key, dataset_name=source.name,
        is_synthetic=source.is_synthetic, kind="baseline", built_at=datetime.now(UTC),
        latest_record=latest_record, parameters=parameters, history=history,
        database_patient_id=patient.id,
    )
    result, reason = risk_of(state, model_path) if with_risk else (None, "Risk prediction was not requested.")
    parameters["cardiac_risk"] = _risk_parameter(result, "predicted", reason)
    return state.model_copy(update={"parameters": dict(sorted(parameters.items(), key=_order))})


def _order(item: tuple[str, Parameter]) -> int:
    return list(PARAMETERS).index(item[0])
