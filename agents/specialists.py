"""The specialist agents as plain typed functions. Each one reads the database and returns an AgentResult.

They do not catch their own errors; the graph node around each one does, so a failure is
recorded and the other agents still run.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from agents.common import AgentResult, Item
from data_engineering.sources import PTBXL
from database.models import CardiacRiskPrediction
from digital_twin.simulator import simulate
from digital_twin.state import PARAMETERS, RISK_DATASETS, Parameter, TwinState, build_twin, risk_of
from digital_twin.storage import save_simulation


def _item(name: str, parameter: Parameter) -> Item:
    info = PARAMETERS[name]
    return Item(label=name, value=parameter.value, unit=info.unit, source=parameter.source,
                origin=parameter.source_dataset, note=parameter.note)


def _not_applicable(agent: str, twin: TwinState, reason: str) -> AgentResult:
    return AgentResult(agent=agent, status="not_applicable",  # type: ignore[arg-type]
                       summary=f"Patient {twin.patient_id} is from {twin.dataset_name}: {reason}")


def risk_agent(session: Session, patient_id: str, dataset: str | None = None) -> AgentResult:
    """Predicted heart-disease risk from the latest measurements (Phase 4 model)."""
    twin = build_twin(session, patient_id, dataset, use_ecg_model=False)
    if twin.dataset not in RISK_DATASETS:
        return _not_applicable("risk_agent", twin,
                               "the risk model needs chest pain type and exercise test values, which PTB-XL does "
                               "not record. Ask about this patient's ECG instead.")
    risk, reason = risk_of(twin)
    if risk is None:
        raise RuntimeError(reason)
    stored = session.scalars(
        select(CardiacRiskPrediction)
        .where(CardiacRiskPrediction.patient_id == twin.database_patient_id,
               CardiacRiskPrediction.source == "predicted")
        .order_by(CardiacRiskPrediction.created_at.desc(), CardiacRiskPrediction.id.desc())
    ).first()
    model = f"{risk.model_name} {risk.model_version}"
    items = [
        Item(label="cardiac_risk", value=risk.probability, unit="probability", source="predicted", origin=model),
        Item(label="predicted_label", value=risk.predicted_label, source="predicted", origin=model),
        *[Item(label=f"contribution: {c.feature}", value=c.contribution, unit="log-odds",
               source="imputed" if c.feature in risk.imputed_features else "predicted", origin=model,
               note=f"value {c.value}; {c.effect} the risk") for c in risk.top_features],
        *[_item(name, twin.parameters[name]) for name, info in PARAMETERS.items()
          if info.risk_feature and twin.parameters[name].source != "unavailable"],
    ]
    return AgentResult(
        agent="risk_agent", status="ok", model=model, items=items,
        summary=(f"Predicted risk of heart disease: {risk.probability:.2f} ({risk.predicted_label.replace('_', ' ')})."
                 + (f" Not measured, so filled with typical values: {', '.join(risk.imputed_features)}."
                    if risk.imputed_features else "")),
        details={"risk": risk.model_dump(mode="json"),
                 "latest_stored_prediction": None if stored is None else {
                     "probability": stored.probability, "model": f"{stored.model_name} {stored.model_version}",
                     "created_at": stored.created_at.isoformat() if stored.created_at else None}},
    )


def ecg_agent(session: Session, patient_id: str, dataset: str | None = None) -> AgentResult:
    """Analysis of the patient's latest ECG (Phase 5 model, heart rate and HRV from the signal)."""
    twin = build_twin(session, patient_id, dataset, use_ecg_model=False)
    if twin.dataset != PTBXL.key:
        return _not_applicable("ecg_agent", twin,
                               "UCI Heart Disease stores no ECG signal, only a resting ECG code "
                               f"({twin.value('resting_ecg')}). Ask about this patient's cardiac risk instead.")
    from models.ecg.predict import analyze_ecg  # loads torch only when an ECG is analysed

    result = analyze_ecg(int(twin.latest_record))
    model = f"{result.model_name} {result.model_version}"
    when = twin.history[-1].recorded_at
    items = [
        Item(label=f"probability {name}", value=value, unit="probability", source="predicted", origin=model)
        for name, value in result.probabilities.items()
    ]
    measured = {"heart_rate": (result.heart_rate_bpm, "bpm"), "hrv_sdnn": (result.hrv.sdnn_ms, "ms"),
                "hrv_rmssd": (result.hrv.rmssd_ms, "ms")}
    for name, (value, unit) in measured.items():
        items.append(Item(label=name, value=value, unit=unit,
                          source="unavailable" if value is None else "measured", origin=PTBXL.key,
                          note=result.hrv.note if name.startswith("hrv") else None))
    items.append(Item(label="signal quality", value=result.quality.status, source="measured", origin=PTBXL.key,
                      note=", ".join(result.quality.issues) or None))
    classes = ", ".join(result.predicted_classes) or "none"
    return AgentResult(
        agent="ecg_agent", status="ok", model=model, items=items,
        summary=(f"ECG {result.record} ({when:%Y-%m-%d}, dates shifted for privacy; latest of {len(twin.history)}): "
                 f"predicted classes {classes}; heart rate {result.heart_rate_bpm} bpm; "
                 f"signal quality {result.quality.status}."),
        details={"ecg": result.model_dump(mode="json")},
    )


def digital_twin_agent(
    session: Session, patient_id: str, scenario: Mapping[str, Any] | None = None, dataset: str | None = None,
    save: bool = True,
) -> AgentResult:
    """The patient's twin and, if a scenario is given, a what-if run (re-runs the risk model).

    A run with changes is saved to simulation_runs, with both risk predictions.
    """
    twin = build_twin(session, patient_id, dataset, use_ecg_model=False)
    result = simulate(twin, dict(scenario or {}))
    run_id = save_simulation(session, result) if save and result.changes else None
    items = [
        Item(label=f"{change.parameter} (scenario)", value=change.after, unit=PARAMETERS[change.parameter].unit,
             source="simulated", note=f"baseline {change.before} ({change.before_source})")
        for change in result.changes
    ]
    if result.baseline_risk and result.scenario_risk:
        model = f"{result.baseline_risk.model_name} {result.baseline_risk.model_version}"
        items += [
            Item(label="cardiac_risk (baseline)", value=result.baseline_risk.probability, unit="probability",
                 source="predicted", origin=model),
            Item(label="cardiac_risk (scenario)", value=result.scenario_risk.probability, unit="probability",
                 source="simulated", origin=model),
            Item(label="risk difference", value=result.risk_difference, unit="probability", source="simulated",
                 origin=model),
        ]
        summary = (f"What-if: predicted risk {result.baseline_risk.probability:.4f} → "
                   f"{result.scenario_risk.probability:.4f} ({result.risk_difference:+.4f}).")
    else:
        model = None
        summary = f"No risk prediction for this patient: {result.risk_unavailable_reason}"
    if not result.changes:
        summary = "No what-if change was given, so this is the baseline twin. " + summary
    if result.not_used_by_risk_model:
        summary += f" Not used by the risk model, so they cannot change the risk: {', '.join(result.not_used_by_risk_model)}."
    known = sum(p.source != "unavailable" for p in twin.parameters.values())
    return AgentResult(
        agent="digital_twin_agent", status="ok", model=model, items=items,
        summary=summary + f" The twin has {known} of {len(twin.parameters)} values; the rest are not recorded.",
        details={"changes": [c.model_dump(mode="json") for c in result.changes],
                 "assumptions": result.assumptions, "disclaimer": result.disclaimer,
                 "twin": {name: p.model_dump(mode="json") for name, p in twin.parameters.items()},
                 "simulation_run_id": run_id},
    )
