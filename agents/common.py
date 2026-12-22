"""Types shared by the agents: one result format, so the aggregator can check and label everything."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Source = Literal["measured", "predicted", "simulated", "imputed", "unavailable"]
AgentName = Literal["risk_agent", "ecg_agent", "digital_twin_agent", "monitoring_agent"]


class Item(BaseModel):
    """One value shown in an answer, with where it came from."""

    model_config = ConfigDict(frozen=True)

    label: str
    value: bool | int | float | str | None
    unit: str | None = None
    source: Source
    origin: str | None = None  # dataset of a measurement, or "model version" of a prediction
    note: str | None = None


class AgentResult(BaseModel):
    """What one agent returns. `status` not_applicable means the question does not fit this patient."""

    agent: AgentName
    status: Literal["ok", "not_applicable", "error"]
    summary: str
    items: list[Item] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)  # extra structured output, JSON-safe
    model: str | None = None  # "name version" of the model used, if any


class AgentFailure(RuntimeError):
    """An agent could not answer for a reason the user should see."""
