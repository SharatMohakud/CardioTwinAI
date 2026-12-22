"""Requests and responses for risk, ECG, twin, simulations, monitoring, agent and analytics.

Results of the existing modules are returned in their own Pydantic types (RiskResult, ECGResult,
TwinState, SimulationResult, MonitoringEvent), so the API adds no second definition of them.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agents.monitoring_agent.rules import MonitoringEvent
from digital_twin.simulator import SimulationResult, SweepPoint
from models.cardiac_risk.predict import RiskInput, RiskResult
from models.ecg.predict import ECGResult


class RiskRequest(RiskInput):
    """The same fields as predict_risk accepts."""


class StoredRisk(BaseModel):
    patient_id: str
    risk: RiskResult
    saved_state_id: int | None  # digital_twin_states row, when saved


class PredictionOut(BaseModel):
    id: int
    source: str
    probability: float
    predicted_label: str
    model_name: str
    model_version: str
    simulation_run_id: int | None
    created_at: datetime | None


class EcgAnalysis(BaseModel):
    patient_id: str | None
    ecg_id: str | None
    recorded_at: datetime | None
    result: ECGResult


class EcgSignal(BaseModel):
    """The first seconds of a stored ECG for plotting. Values in mV, R-peaks from lead II."""

    ecg_id: str
    patient_id: str
    recorded_at: datetime | None
    sampling_rate: int
    seconds: float
    leads: dict[str, list[float]]  # lead name -> samples
    r_peaks_s: list[float]  # R-peak times in seconds (lead II)
    heart_rate_bpm: float | None
    source: str = "measured"


class EcgUploadOut(BaseModel):
    upload_id: str
    file_format: str
    sampling_rate: int
    samples: int
    leads: int
    size_bytes: int
    sha256: str
    patient_id: str | None
    result: ECGResult


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    changes: dict[str, Any] = Field(default_factory=dict, examples=[{"systolic_bp": 130}])
    save: bool = True


class SimulationOut(BaseModel):
    run_id: int | None
    result: SimulationResult


class RunOut(BaseModel):
    run_id: int
    created_at: datetime | None
    changes: list
    risk_difference: float | None


class SensitivityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    parameter: str = Field(examples=["systolic_bp"])
    start: float
    stop: float
    step: float = Field(gt=0)


class SensitivityOut(BaseModel):
    patient_id: str
    parameter: str
    points: list[SweepPoint]
    disclaimer: str


class MonitoringOut(BaseModel):
    patient_id: str
    summary: str
    events: list[MonitoringEvent]
    counts: dict[str, int]
    rules: str
    saved: bool


class EventOut(BaseModel):
    id: int
    event_type: str
    severity: str
    parameter: str | None
    value: str | None
    threshold: str | None
    message: str
    value_source: str
    measured_at: datetime | None
    agent_log_id: int | None
    created_at: datetime | None


class AgentQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000, examples=["Analyze the cardiac risk of patient cleveland-0001"])
    patient_id: str | None = Field(None, max_length=40, description="for questions like 'this patient'")
    dataset: str | None = None


class AgentLogOut(BaseModel):
    run_id: str
    query: str
    status: str
    intents: list
    agents: list
    errors: list
    trace: list
    classifier: str
    duration_ms: float | None
    created_at: datetime | None
