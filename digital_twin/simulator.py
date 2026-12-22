"""What-if scenarios: change some values of a twin and predict the risk again.

    result = simulate(twin, {"systolic_bp": 130})
    sweep = sensitivity(twin, "systolic_bp", range(100, 181, 10))

This re-runs the Phase 4 risk model with changed inputs. It shows how the MODEL's prediction
responds, not how the patient's body would respond. The model learned associations from
1980s data; they are not causal effects. Results are deterministic: the same twin and
scenario always give the same numbers.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from digital_twin.state import PARAMETERS, Parameter, TwinState, Value, _risk_parameter, risk_of
from models.cardiac_risk.predict import MODEL_PATH, RiskResult

DISCLAIMER = (
    "Model-based what-if estimate. It shows how the risk model's prediction changes, not what would "
    "happen to the patient. It is not a physiologically validated simulation, and the associations "
    "the model learned are not causal effects. Not for medical decisions."
)

ALIASES = {
    "trestbps": "systolic_bp", "resting_bp": "systolic_bp", "sbp": "systolic_bp",
    "dbp": "diastolic_bp", "chol": "cholesterol", "thalach": "max_heart_rate",
    "oldpeak": "st_depression", "fbs": "fasting_blood_sugar_high", "restecg": "resting_ecg",
    "exang": "exercise_angina", "cp": "chest_pain_type", "glucose": "fasting_glucose",
    "hr": "heart_rate", "sdnn": "hrv_sdnn", "rmssd": "hrv_rmssd", "slope": "st_slope", "ca": "major_vessels",
}

GENERAL_ASSUMPTIONS = [
    "Every value that is not changed keeps its baseline value.",
    "Each change is applied on its own. In reality, changing one value (for example blood pressure "
    "with medicine) also changes others; the scenario does not model that.",
    "The risk model learned associations from people referred for heart tests in the 1980s. "
    "A lower prediction does not mean the change would lower the patient's real risk.",
]


class ScenarioError(ValueError):
    """A change names an unknown parameter, one that cannot be changed, or an implausible value."""


class Change(BaseModel):
    parameter: str
    before: Value
    before_source: str
    after: Value
    used_by_risk_model: bool


class SimulationResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    patient_id: str
    dataset: str
    baseline: TwinState
    scenario: TwinState
    baseline_risk: RiskResult | None  # source "predicted"
    scenario_risk: RiskResult | None  # a prediction from what-if values, so "simulated"
    risk_difference: float | None  # scenario minus baseline probability
    risk_unavailable_reason: str | None
    changes: list[Change]
    changed_risk_features: list[str]
    not_used_by_risk_model: list[str]
    assumptions: list[str]
    disclaimer: str = DISCLAIMER


class SweepPoint(BaseModel):
    value: float
    probability: float
    source: str = "simulated"


def canonical_name(name: str) -> str:
    key = str(name).strip().lower()
    key = ALIASES.get(key, key)
    if key not in PARAMETERS:
        raise ScenarioError(f"{name}: unknown parameter (allowed: {', '.join(changeable())})")
    if not PARAMETERS[key].changeable:
        raise ScenarioError(f"{name}: cannot be changed in a scenario")
    return key


def changeable() -> list[str]:
    return [name for name, info in PARAMETERS.items() if info.changeable]


def check_value(name: str, value: Any) -> Value:
    """The value converted to the parameter's type, or ScenarioError if it is not plausible."""
    info = PARAMETERS[name]
    text = str(value).strip().lower()
    if info.kind == "yes/no":
        if isinstance(value, bool):
            return value
        if text in ("1", "true", "yes"):
            return True
        if text in ("0", "false", "no"):
            return False
        raise ScenarioError(f"{name}: give yes or no, not {value!r}")
    if isinstance(value, bool):
        raise ScenarioError(f"{name}: give a number, not {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ScenarioError(f"{name}: give a number, not {value!r}") from None
    if not math.isfinite(number):
        raise ScenarioError(f"{name}: give a finite number")
    if info.kind == "code":
        if number not in info.valid:
            raise ScenarioError(f"{name}: must be one of {list(info.valid)} ({info.description})")
        return int(number)
    low, high = info.valid
    if not low <= number <= high:
        raise ScenarioError(f"{name}: {value} is outside the plausible range {low}-{high} {info.unit or ''}".strip())
    return int(number) if number.is_integer() else number


def _apply(twin: TwinState, changes: Mapping[str, Any]) -> tuple[TwinState, list[Change]]:
    if not isinstance(changes, Mapping):
        raise ScenarioError("changes must be a dictionary of parameter names and values")
    checked: dict[str, Value] = {}
    for name, value in changes.items():
        key = canonical_name(name)
        if key in checked:
            raise ScenarioError(f"{name}: set twice")
        checked[key] = check_value(key, value)

    parameters = dict(twin.parameters)
    found = []
    for key, value in checked.items():
        before = twin.parameters[key]
        found.append(Change(parameter=key, before=before.value, before_source=before.source,
                            after=value, used_by_risk_model=PARAMETERS[key].risk_feature is not None))
        parameters[key] = Parameter(
            value=value, unit=PARAMETERS[key].unit, source="simulated", source_dataset=None, timestamp=None,
            note=f"What-if value, not a measurement. Baseline: {before.value} ({before.source}).",
        )
    scenario = twin.model_copy(update={"kind": "scenario", "built_at": datetime.now(UTC), "parameters": parameters})
    return scenario, found


def simulate(twin: TwinState, changes: Mapping[str, Any], model_path: Path = MODEL_PATH) -> SimulationResult:
    """Baseline and scenario risk, the difference, what changed and the assumptions behind it.

    Only reads the twin; nothing is written to the database (see digital_twin.storage).
    """
    scenario, found = _apply(twin, changes)
    baseline_risk, reason = risk_of(twin, model_path)
    scenario_risk, _ = risk_of(scenario, model_path)
    parameters = dict(scenario.parameters)
    parameters["cardiac_risk"] = _risk_parameter(scenario_risk, "simulated", reason)
    scenario = scenario.model_copy(update={"parameters": parameters})

    unused = [change.parameter for change in found if not change.used_by_risk_model]
    assumptions = list(GENERAL_ASSUMPTIONS)
    for change in found:
        name = change.parameter
        if not change.used_by_risk_model:
            assumptions.append(f"{name} is not used by the risk model, so changing it cannot change the predicted risk.")
        if change.before_source == "imputed":
            assumptions.append(f"{name} was not measured; the baseline used the risk model's typical value {change.before}.")
        if change.before_source == "unavailable":
            assumptions.append(f"{name} is not recorded for this patient; the scenario value has no measured baseline.")
        if name == "age":
            assumptions.append("Changing age changes only the model input; real ageing changes other values too.")
    if reason:
        assumptions.append(f"No risk prediction: {reason}")

    difference = None
    if baseline_risk and scenario_risk:
        difference = round(scenario_risk.probability - baseline_risk.probability, 4)
    return SimulationResult(
        patient_id=twin.patient_id, dataset=twin.dataset, baseline=twin, scenario=scenario,
        baseline_risk=baseline_risk, scenario_risk=scenario_risk, risk_difference=difference,
        risk_unavailable_reason=reason, changes=found,
        changed_risk_features=[c.parameter for c in found if c.used_by_risk_model and c.before != c.after],
        not_used_by_risk_model=unused, assumptions=assumptions,
    )


def sensitivity(
    twin: TwinState, parameter: str, values: Iterable[float], model_path: Path = MODEL_PATH
) -> list[SweepPoint]:
    """Predicted risk while ONE parameter takes each value and everything else stays at baseline."""
    key = canonical_name(parameter)
    if PARAMETERS[key].kind != "number":
        raise ScenarioError(f"{parameter}: a sweep needs a numeric parameter")
    points = []
    for value in values:
        scenario, _ = _apply(twin, {key: value})
        result, reason = risk_of(scenario, model_path)
        if result is None:
            raise ScenarioError(f"no risk prediction for this patient: {reason}")
        points.append(SweepPoint(value=float(value), probability=result.probability))
    return points
