"""Rule-based understanding of a question: which agents, which patient, which what-if values.

No language model is used. Keywords and regular expressions decide; the rules are listed in
docs/AGENTS.md. `llm_classifier` is the place for a future LLM classifier (not implemented).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from config.settings import get_settings

# Order in which agents run when several are needed. The twin comes first because it chains into risk.
AGENT_ORDER = ["digital_twin_agent", "risk_agent", "ecg_agent", "monitoring_agent"]

KEYWORDS = {
    "risk_agent": [r"\brisk", r"\bchance", r"\bprobability", r"\blikel(?:y|ihood)", r"heart disease",
                   r"\bpredict", r"\bprognos"],
    "ecg_agent": [r"\b(?:ecg|ekg)s?\b", r"electrocardiogra", r"\brhythm", r"arrhythm", r"\bhrv\b",
                  r"heart rate variability", r"\bwaveform", r"\btracing"],
    "digital_twin_agent": [r"what if", r"what happens", r"\bsimulat", r"\bscenario", r"\bdigital twin",
                           r"\btwin\b", r"\bwould\b.*\b(?:change|risk)", r"\bif\b.*\b(?:changes?|changed|drops?|"
                           r"rises?|were|was|goes|went|lowered|raised|reduced|increased)\b"],
    "monitoring_agent": [r"\btrends?\b", r"\bmonitor", r"\balerts?\b", r"\bwarnings?\b", r"\bhistory\b",
                         r"over time", r"health status", r"\babnormal", r"\bflags?\b", r"\bvitals?\b",
                         r"\bcheck[- ]?up", r"\bthresholds?\b"],
}
EVERYTHING = [r"\bfull (?:report|review|analysis)", r"\boverview\b", r"\beverything\b", r"\ball agents\b",
              r"\bcomplete (?:report|review|analysis)"]

UCI_ID = re.compile(r"\b(cleveland|hungary|switzerland|va_long_beach|va-long-beach)[-_ ](\d{1,4})\b", re.I)
PTBXL_ID = re.compile(r"\b(?:patient|ptb-?xl(?: patient)?)\s*(?:id\s*)?(?:no\.?\s*|number\s*|#\s*)?(\d{1,5})\b", re.I)

# What-if parameters: phrases, longest first so "diastolic blood pressure" is not read as "blood pressure".
PARAMETER_PHRASES = {
    "diastolic blood pressure": "diastolic_bp", "diastolic pressure": "diastolic_bp", "diastolic": "diastolic_bp",
    "dbp": "diastolic_bp",
    "systolic blood pressure": "systolic_bp", "systolic pressure": "systolic_bp", "systolic": "systolic_bp",
    "resting blood pressure": "systolic_bp", "blood pressure": "systolic_bp", "sbp": "systolic_bp",
    "trestbps": "systolic_bp", "bp": "systolic_bp",
    "cholesterol": "cholesterol", "chol": "cholesterol",
    "maximum heart rate": "max_heart_rate", "max heart rate": "max_heart_rate", "thalach": "max_heart_rate",
    "resting heart rate": "heart_rate", "heart rate": "heart_rate", "pulse": "heart_rate",
    "st depression": "st_depression", "oldpeak": "st_depression",
    "oxygen saturation": "spo2", "spo2": "spo2",
    "fasting glucose": "fasting_glucose", "blood glucose": "fasting_glucose", "glucose": "fasting_glucose",
    "weight": "weight", "age": "age",
}
_PHRASES = sorted(PARAMETER_PHRASES, key=len, reverse=True)
PARAMETER_VALUE = re.compile(
    r"\b(?P<name>" + "|".join(re.escape(p) for p in _PHRASES) + r")\b"
    r"(?:'s)?(?:\s+(?:level|value|reading))?"
    r"(?:\s+(?:changes|changed|change|goes|went|drops|dropped|falls|fell|rises|rose|is|was|were|becomes|"
    r"became|set|lowered|raised|reduced|increased|decreased|of|at|to|=|from \d+(?:\.\d+)? to))*"
    r"\s*(?:to|=|:|of|at)?\s*(?P<value>-?\d+(?:\.\d+)?)",
    re.I,
)


@dataclass
class Understanding:
    intents: list[str] = field(default_factory=list)
    patient_id: str | None = None
    scenario: dict[str, float] = field(default_factory=dict)
    classifier: str = "rules"
    notes: list[str] = field(default_factory=list)


def find_patient(query: str) -> str | None:
    found = UCI_ID.search(query)
    if found:
        site = found.group(1).lower().replace("-", "_")
        return f"{site}-{int(found.group(2)):04d}"
    found = PTBXL_ID.search(query)
    return found.group(1) if found else None


def find_scenario(query: str) -> dict[str, float]:
    scenario: dict[str, float] = {}
    for match in PARAMETER_VALUE.finditer(query):
        name = PARAMETER_PHRASES[match.group("name").lower()]
        scenario.setdefault(name, float(match.group("value")))
    return scenario


def detect(query: str, patient_id: str | None = None) -> Understanding:
    """Rule-based intent detection. `patient_id` is used when the question names none ("this patient")."""
    text = query.lower()
    understanding = Understanding(patient_id=find_patient(query) or patient_id)
    found = {agent for agent, patterns in KEYWORDS.items() if any(re.search(p, text) for p in patterns)}

    scenario = find_scenario(query) if "digital_twin_agent" in found else {}
    if scenario:
        understanding.scenario = scenario
    elif "digital_twin_agent" in found and not re.search(r"\btwin\b|\bsimulat|\bscenario", text):
        # "what happens" without any value to change is not a what-if question.
        found.discard("digital_twin_agent")
        understanding.notes.append("No value to change was found, so no what-if run.")
    if any(re.search(p, text) for p in EVERYTHING):
        found |= {"risk_agent", "ecg_agent", "monitoring_agent"}
    if "digital_twin_agent" in found:
        found.add("risk_agent")  # the twin route chains into the risk agent
    understanding.intents = [agent for agent in AGENT_ORDER if agent in found]
    return understanding


# ---------------------------------------------------------------------------------------------
# HOOK FOR A FUTURE LLM CLASSIFIER. Not implemented: no LLM is called anywhere in this project.
# To add one, implement this function to return an Understanding, keep the rule-based `detect` as
# the fallback, and never send patient data to a provider without the owner's explicit approval.
# ---------------------------------------------------------------------------------------------
def llm_classifier(query: str, patient_id: str | None) -> Understanding | None:  # pragma: no cover
    return None


def understand(query: str, patient_id: str | None = None) -> Understanding:
    """LLM_PROVIDER=none (the default) uses the rules only."""
    provider = get_settings().llm_provider
    if provider != "none":
        found = llm_classifier(query, patient_id)
        if found is not None:
            return found
        result = detect(query, patient_id)
        result.notes.append(f"LLM_PROVIDER={provider} is set, but no LLM classifier exists; the rules were used.")
        return result
    return detect(query, patient_id)
