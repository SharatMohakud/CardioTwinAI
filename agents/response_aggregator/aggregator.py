"""Combine the agents' results into one answer: a text from templates and a structured response.

Every item keeps its source (measured, predicted, simulated, imputed, unavailable), the agent that
produced it and the model version. Results that do not match the AgentResult format are not shown;
they are listed as errors instead.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from agents.common import AgentResult

DISCLAIMER = (
    "CardioTwin AI is a research and educational prototype, not a medical device. Predictions and "
    "what-if results are model outputs, not diagnoses or treatment advice. Monitoring limits are "
    "configurable and educational, not clinical advice."
)
TITLES = {
    "risk_agent": "Cardiac risk",
    "ecg_agent": "ECG analysis",
    "digital_twin_agent": "What-if (digital twin)",
    "monitoring_agent": "Health monitoring",
}
CAPABILITIES = [
    ("cardiac risk of a UCI patient", "Analyze the cardiac risk of patient cleveland-0001"),
    ("ECG of a PTB-XL patient", "Analyze the ECG of patient 9898"),
    ("what-if scenarios", "What happens if cleveland-0001's systolic blood pressure changes to 130?"),
    ("health trends and monitoring flags", "Show the health trends for cleveland-0001"),
]


def fallback_text() -> str:
    lines = ["I could not tell what you would like to know. I can answer questions about:"]
    lines += [f"  - {what}, e.g. \"{example}\"" for what, example in CAPABILITIES]
    lines.append("Name the patient with their dataset id: cleveland-0001, hungary-0042, ... (UCI) or patient 9898 (PTB-XL).")
    return "\n".join(lines)


def _value(item: Mapping[str, Any]) -> str:
    value = item["value"]
    if item["source"] == "unavailable" or value is None:
        return ""
    if isinstance(value, float):
        value = f"{value:.4g}"
    unit = item.get("unit")
    return f"{value} {unit}" if unit and unit != "probability" else str(value)


def _section_text(section: Mapping[str, Any]) -> list[str]:
    lines = [f"[{TITLES[section['agent']]}] {section['summary']}"]
    if section["status"] == "ok":
        for item in section["items"]:
            origin = f"; {item['origin']}" if item.get("origin") else ""
            shown = _value(item)
            lines.append(f"  - {item['label']}{': ' + shown if shown else ''} ({item['source']}{origin})")
    return lines


def aggregate(state: Mapping[str, Any]) -> dict[str, Any]:
    """The structured response and its text, from the graph state."""
    sections, errors = [], list(state.get("errors", []))
    for raw in state.get("agent_results", []):
        try:
            result = AgentResult.model_validate(raw)
        except ValidationError as exc:
            errors.append({"agent": raw.get("agent", "unknown") if isinstance(raw, Mapping) else "unknown",
                           "type": "invalid_output", "message": str(exc).splitlines()[0]})
            continue
        section = result.model_dump(mode="json")
        for item in section["items"]:
            item["agent"] = result.agent
            item["model"] = result.model
        sections.append(section)

    patient = state.get("patient_id")
    lines = []
    if patient and state.get("dataset_name"):
        lines.append(f"Patient {patient} ({state['dataset_name']})")
        lines.append("")
    for section in sections:
        lines += _section_text(section)
        lines.append("")
    if errors:
        lines.append("Problems:")
        lines += [f"  - {error['agent']}: {error['message']}" for error in errors]
        lines.append("")
    for note in state.get("notes", []):
        lines.append(note)
        lines.append("")
    twin = next((s for s in sections if s["agent"] == "digital_twin_agent"), None)
    if twin and twin["details"].get("assumptions"):
        lines.append("What-if assumptions:")
        lines += [f"  - {line}" for line in twin["details"]["assumptions"]]
        lines.append("")
    lines.append(DISCLAIMER)

    return {
        "query": state.get("query"),
        "patient_id": patient,
        "dataset": state.get("dataset"),
        "intents": state.get("intents", []),
        "scenario": state.get("scenario", {}),
        "classifier": state.get("classifier", "rules"),
        "answer": "\n".join(lines),
        "sections": sections,
        "errors": errors,
        "notes": state.get("notes", []),
        "trace": state.get("trace", []),
        "disclaimer": DISCLAIMER,
    }
