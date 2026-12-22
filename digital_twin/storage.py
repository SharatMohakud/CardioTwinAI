"""Save twins, simulation runs and risk predictions.

These functions only INSERT into digital_twin_states, simulation_runs and
cardiac_risk_predictions. Measured rows (patients, clinical_records, ecg_records) are
never changed: `_refuse_measured_changes` stops the save if any of them is modified.
"""
from __future__ import annotations

from pathlib import Path

from sqlalchemy.orm import Session

from database.models import (
    CardiacRiskPrediction,
    ClinicalRecord,
    Dataset,
    DigitalTwinState,
    EcgRecord,
    Patient,
    SimulationRun,
)
from digital_twin.simulator import SimulationResult
from digital_twin.state import TwinState, risk_of
from models.cardiac_risk.predict import MODEL_PATH, RiskResult

MEASURED = (Dataset, Patient, ClinicalRecord, EcgRecord)


class MeasuredDataError(RuntimeError):
    """Something tried to change measured data while saving a twin or simulation."""


def _refuse_measured_changes(session: Session) -> None:
    modified = [item for item in session.dirty if isinstance(item, MEASURED) and session.is_modified(item)]
    deleted = [item for item in session.deleted if isinstance(item, MEASURED)]
    if modified or deleted:
        raise MeasuredDataError("measured data must not be changed by the digital twin")


def _state_row(state: TwinState) -> DigitalTwinState:
    return DigitalTwinState(
        patient_id=state.database_patient_id, kind=state.kind,
        state=state.model_dump(mode="json"), built_at=state.built_at,
    )


def _prediction_row(
    state: TwinState, risk: RiskResult, source: str, twin_row: DigitalTwinState, run: SimulationRun | None
) -> CardiacRiskPrediction:
    return CardiacRiskPrediction(
        patient_id=state.database_patient_id, twin_state=twin_row, simulation_run=run, source=source,
        probability=risk.probability, predicted_label=risk.predicted_label,
        model_name=risk.model_name, model_version=risk.model_version,
        input_features=state.risk_features(), imputed_features=risk.imputed_features,
    )


def save_twin(session: Session, state: TwinState, model_path: Path = MODEL_PATH) -> int:
    """Store a baseline twin and, if there is one, its risk prediction. Returns the state id."""
    _refuse_measured_changes(session)
    row = _state_row(state)
    session.add(row)
    risk, _ = risk_of(state, model_path)
    if risk is not None:
        session.add(_prediction_row(state, risk, "predicted", row, None))
    session.flush()
    return row.id


def save_simulation(session: Session, result: SimulationResult) -> int:
    """Store both states, the run and the two predictions. Returns the run id."""
    _refuse_measured_changes(session)
    baseline, scenario = _state_row(result.baseline), _state_row(result.scenario)
    run = SimulationRun(
        patient_id=result.baseline.database_patient_id, baseline_state=baseline, scenario_state=scenario,
        changes=[change.model_dump(mode="json") for change in result.changes],
        assumptions=result.assumptions, risk_difference=result.risk_difference,
    )
    session.add_all([baseline, scenario, run])
    if result.baseline_risk is not None:
        session.add(_prediction_row(result.baseline, result.baseline_risk, "predicted", baseline, run))
    if result.scenario_risk is not None:
        session.add(_prediction_row(result.scenario, result.scenario_risk, "simulated", scenario, run))
    session.flush()
    return run.id
