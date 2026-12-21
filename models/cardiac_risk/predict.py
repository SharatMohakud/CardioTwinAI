"""Risk prediction for one person, using the saved model.

    from models.cardiac_risk.predict import predict_risk
    predict_risk({"age": 54, "sex": "male", "chest_pain_type": 4})
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from config.settings import PROJECT_ROOT
from data_engineering.heart_disease import PLAUSIBLE_RANGES
from models.cardiac_risk.explain import feature_contributions

MODEL_PATH = PROJECT_ROOT / "models" / "cardiac_risk" / "artifacts" / "risk_model.joblib"
TOP_FEATURES = 5
DISCLAIMER = (
    "Research and educational prototype. This is a model prediction, not a measurement or a "
    "diagnosis. Do not use it for medical decisions."
)


class RiskInputError(ValueError):
    """The features are missing, unknown or outside the accepted range."""


class ModelNotTrainedError(RuntimeError):
    """The saved model file does not exist."""


def _measurement(column: str) -> Any:
    low, high = PLAUSIBLE_RANGES[column]
    return Field(default=None, ge=low, le=high, allow_inf_nan=False)


class RiskInput(BaseModel):
    """Accepted features. The optional ones are imputed by the model when missing."""

    model_config = ConfigDict(extra="forbid")

    age: float = Field(
        ge=PLAUSIBLE_RANGES["age"][0], le=PLAUSIBLE_RANGES["age"][1], allow_inf_nan=False
    )
    sex: Literal["male", "female"]
    # 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 no symptoms
    chest_pain_type: Literal[1, 2, 3, 4]
    resting_bp: float | None = _measurement("trestbps")
    cholesterol: float | None = _measurement("chol")
    max_heart_rate: float | None = _measurement("thalach")
    st_depression: float | None = _measurement("oldpeak")
    fasting_blood_sugar_high: bool | None = None
    # 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy
    resting_ecg: Literal[0, 1, 2] | None = None
    exercise_angina: bool | None = None


class FeatureContribution(BaseModel):
    feature: str
    value: bool | float | str | None  # None: not given, so the model used a typical training value
    contribution: float  # in the model's unit; positive raises the predicted risk
    effect: Literal["raises", "lowers"]


class RiskResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    probability: float = Field(ge=0, le=1)
    predicted_label: Literal["heart_disease", "no_heart_disease"]
    top_features: list[FeatureContribution]
    imputed_features: list[str]
    model_name: str
    model_version: str
    source: Literal["predicted"] = "predicted"
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=2)
def load_model(path: Path = MODEL_PATH) -> dict[str, Any]:
    """The saved pipeline, training averages and model card.

    joblib files can run code when opened, so only load files made by train.py.
    """
    if not path.exists():
        raise ModelNotTrainedError(
            f"{path.name} not found; run: python -m models.cardiac_risk.train"
        )
    return joblib.load(path)


def _validate(features: Mapping[str, Any]) -> RiskInput:
    if not isinstance(features, Mapping):
        raise RiskInputError("features must be a dictionary of feature names and values")
    try:
        return RiskInput.model_validate(dict(features))
    except ValidationError as exc:
        problems = []
        for error in exc.errors():
            name = ".".join(str(part) for part in error["loc"])
            if error["type"] == "extra_forbidden":
                problems.append(f"{name}: unknown feature (allowed: {', '.join(RiskInput.model_fields)})")
            else:
                problems.append(f"{name}: {error['msg']}")
        raise RiskInputError("; ".join(problems)) from exc


def predict_risk(features: Mapping[str, Any], model_path: Path = MODEL_PATH) -> RiskResult:
    """Predicted probability of heart disease, with the measurements that moved it most."""
    values = _validate(features).model_dump()
    bundle = load_model(model_path)
    pipeline, card = bundle["pipeline"], bundle["card"]

    row = pd.DataFrame([{name: values[name] for name in card["features"]}])
    numeric = row.columns.drop("sex")
    row[numeric] = row[numeric].astype("float64")

    probability = float(pipeline.predict_proba(row)[0, 1])
    contributions = feature_contributions(pipeline, row, bundle["background"]).iloc[0]
    strongest = contributions.reindex(contributions.abs().sort_values(ascending=False).index)
    return RiskResult(
        probability=round(probability, 4),
        predicted_label="heart_disease" if probability >= card["threshold"] else "no_heart_disease",
        top_features=[
            FeatureContribution(
                feature=name,
                value=values[name],
                contribution=round(float(amount), 4),
                effect="raises" if amount > 0 else "lowers",
            )
            for name, amount in strongest.head(TOP_FEATURES).items()
        ],
        imputed_features=[name for name in card["features"] if values[name] is None],
        model_name=card["model_name"],
        model_version=card["model_version"],
    )


if __name__ == "__main__":
    example = {
        "age": 58, "sex": "male", "chest_pain_type": 4, "resting_bp": 145,
        "max_heart_rate": 120, "exercise_angina": True, "st_depression": 1.8,
    }
    print(json.dumps(predict_risk(example).model_dump(), indent=2))
