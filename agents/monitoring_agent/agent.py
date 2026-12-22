"""Health Monitoring Agent: checks a patient's stored measurements against configurable rules."""
from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sqlalchemy.orm import Session

from agents.common import AgentResult, Item
from agents.monitoring_agent.rules import CONFIG_PATH, MonitoringEvent, check, load_config
from config import get_settings
from data_engineering.sources import PTBXL
from database.models import HealthMonitoringEvent
from digital_twin.state import Parameter, TwinState, build_twin

SEVERITY_ORDER = {"critical": 0, "warning": 1, "info": 2}


@lru_cache(maxsize=2)
def _ecg_cache(path: Path | None = None) -> pd.DataFrame | None:
    """Heart rate, HRV and quality per ECG, calculated in Phase 5 (data/processed/ecg/index.csv)."""
    if path is None:  # same folder as models.ecg.dataset.cache_folder(), without importing torch
        path = get_settings().data_dir / "processed" / "ecg" / "index.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, index_col="ecg_id", keep_default_na=False, na_values=[""])


def _from_cache(row: pd.Series, column: str):
    value = row.get(column)
    return None if value is None or (isinstance(value, float) and pd.isna(value)) else value


def ecg_values(twin: TwinState, cache: pd.DataFrame | None) -> tuple[dict[str, Parameter], dict[str, float | None]]:
    """For a PTB-XL twin: measured heart rate, HRV and quality of the latest ECG, and heart rate per ECG."""
    if twin.dataset != PTBXL.key or cache is None:
        return {}, {}
    rates = {}
    for entry in twin.history:
        ecg = int(entry.record_id)
        rates[entry.record_id] = float(cache.at[ecg, "heart_rate"]) if ecg in cache.index and not pd.isna(
            cache.at[ecg, "heart_rate"]) else None
    latest = int(twin.latest_record)
    if latest not in cache.index:
        return {}, rates
    row = cache.loc[latest]
    when = twin.history[-1].recorded_at
    note = f"Calculated from ECG {latest} (10 s) in Phase 5."
    found = {}
    for name, column, unit in (("heart_rate", "heart_rate", "bpm"), ("hrv_sdnn", "sdnn_ms", "ms"),
                               ("hrv_rmssd", "rmssd_ms", "ms")):
        value = _from_cache(row, column)
        if value is not None:
            found[name] = Parameter(value=round(float(value), 1), unit=unit, source="measured",
                                    source_dataset=PTBXL.key, timestamp=when, note=note)
    issues = _from_cache(row, "quality_issues")
    found["ecg_quality"] = Parameter(value="ok" if not issues else f"poor: {issues.replace(' ', ', ')}",
                                     unit=None, source="measured", source_dataset=PTBXL.key,
                                     timestamp=when, note=note)
    return found, rates


def monitor_twin(
    twin: TwinState, now: datetime | None = None, cache: pd.DataFrame | None = None,
    config_path: Path = CONFIG_PATH,
) -> list[MonitoringEvent]:
    """Events for one twin, most severe first."""
    extra, rates = ecg_values(twin, cache)
    parameters = {**twin.parameters, **extra}
    history = [(entry.recorded_at, {**entry.values, "heart_rate": rates.get(entry.record_id)})
               for entry in twin.history]
    events = check(parameters, history, now or datetime.now(UTC), config_path)
    return sorted(events, key=lambda event: SEVERITY_ORDER[event.severity])


def save_events(session: Session, twin: TwinState, events: list[MonitoringEvent], agent_log_id: int | None,
                config_path: Path = CONFIG_PATH) -> None:
    version = int(load_config(config_path)["version"])
    session.add_all(
        HealthMonitoringEvent(
            patient_id=twin.database_patient_id, agent_log_id=agent_log_id, event_type=event.event_type,
            severity=event.severity, parameter=event.parameter,
            value=None if event.value is None else str(event.value)[:200], threshold=event.threshold,
            message=event.message, value_source=event.source, rules_version=version,
            measured_at=None if event.measured_at is None else event.measured_at.replace(tzinfo=None),
        )
        for event in events
    )
    session.flush()


def monitoring_agent(
    session: Session,
    patient_id: str,
    dataset: str | None = None,
    agent_log_id: int | None = None,
    save: bool = True,
    now: datetime | None = None,
) -> AgentResult:
    twin = build_twin(session, patient_id, dataset, use_ecg_model=False, with_risk=False)
    events = monitor_twin(twin, now, _ecg_cache() if twin.dataset == PTBXL.key else None)
    if save:
        save_events(session, twin, events, agent_log_id)
    counts = Counter(event.severity for event in events)
    flags = Counter(e.severity for e in events if e.event_type in ("threshold", "change_from_baseline"))
    trends = [e for e in events if e.event_type == "trend"]
    summary = (f"Flags from the configured limits: {flags['critical']} critical, {flags['warning']} warning, "
               f"{flags['info']} info.")
    if trends:
        summary += " Trends: " + "; ".join(e.message for e in trends) + "."
    elif any(e.event_type == "insufficient_history" for e in events):
        summary += " Insufficient history for trends."
    return AgentResult(
        agent="monitoring_agent", status="ok", summary=summary,
        items=[
            Item(label=f"{event.severity}: {event.message}", value=event.value, source=event.source,  # type: ignore[arg-type]
                 origin=f"{twin.dataset} / thresholds v{load_config()['version']}", note=event.threshold)
            for event in events
        ],
        details={"events": [event.model_dump(mode="json") for event in events],
                 "counts": dict(counts), "rules": load_config()["label"]},
        model=f"monitoring rules v{load_config()['version']}",
    )
