"""Health monitoring rules: thresholds, change from baseline, trends and missing data.

The thresholds live in thresholds.yaml, with the source of each one. They are configurable and
educational, not clinical advice. Everything here is pure: same input, same events.
"""
from __future__ import annotations

import operator
from collections.abc import Mapping, Sequence
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from digital_twin.state import Parameter

CONFIG_PATH = Path(__file__).with_name("thresholds.yaml")
OPERATORS = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
             "==": operator.eq, "!=": operator.ne}

EventType = Literal[
    "threshold", "change_from_baseline", "trend", "insufficient_history",
    "missing", "unavailable", "outdated", "undated", "caveat",
]
Severity = Literal["info", "warning", "critical"]


class MonitoringEvent(BaseModel):
    model_config = ConfigDict(frozen=True)

    event_type: EventType
    severity: Severity
    parameter: str | None
    value: bool | int | float | str | None
    threshold: str | None  # the rule that fired, e.g. ">= 140 mmHg"
    message: str
    source: str  # source of the value: measured, imputed, unavailable ...
    measured_at: datetime | None


class ConfigError(ValueError):
    """thresholds.yaml is missing something or has an invalid rule."""


@lru_cache(maxsize=4)
def load_config(path: Path = CONFIG_PATH) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    for name, entry in config.get("thresholds", {}).items():
        for rule in entry["rules"]:
            if rule.get("op") not in OPERATORS or rule.get("severity") not in ("info", "warning", "critical"):
                raise ConfigError(f"{path.name}: invalid rule for {name}: {rule}")
    for key in ("label", "thresholds", "change_from_baseline", "trend_tolerance", "expected", "outdated_after_days"):
        if key not in config:
            raise ConfigError(f"{path.name}: missing '{key}'")
    return config


def _threshold_events(parameters: Mapping[str, Parameter], config: dict) -> list[MonitoringEvent]:
    events = []
    for name, entry in config["thresholds"].items():
        parameter = parameters.get(name)
        # Only measured values are judged; imputed values are typical training values, not this patient's.
        if parameter is None or parameter.source != "measured":
            continue
        for rule in entry["rules"]:
            value = parameter.value
            if isinstance(rule["value"], (int, float)) and not isinstance(rule["value"], bool):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
            if OPERATORS[rule["op"]](value, rule["value"]):
                unit = f" {entry['unit']}" if entry.get("unit") else ""
                events.append(MonitoringEvent(
                    event_type="threshold", severity=rule["severity"], parameter=name, value=value,
                    threshold=f"{rule['op']} {rule['value']}{unit}", message=rule["message"],
                    source=parameter.source, measured_at=parameter.timestamp,
                ))
                break
    return events


def _series(history: Sequence[tuple[datetime | None, Mapping[str, Any]]], name: str) -> list[float]:
    return [float(values[name]) for _, values in history
            if values.get(name) is not None and not isinstance(values.get(name), bool)]


def _history_events(history, config: dict) -> list[MonitoringEvent]:
    events, too_short = [], []
    for name, tolerance in config["trend_tolerance"].items():
        values = _series(history, name)
        if not values:
            continue
        if len(values) < 2:
            too_short.append(name)
            continue
        change = values[-1] - values[0]
        direction = "stable" if abs(change) < tolerance else ("rising" if change > 0 else "falling")
        events.append(MonitoringEvent(
            event_type="trend", severity="info", parameter=name, value=direction,
            threshold=f"stable if the change is below {tolerance}",
            message=f"{name} is {direction} over {len(values)} measurements ({values[0]:g} to {values[-1]:g})",
            source="measured", measured_at=history[-1][0],
        ))
        limit = config["change_from_baseline"].get(name)
        if limit is not None and abs(change) >= limit:
            events.append(MonitoringEvent(
                event_type="change_from_baseline", severity="warning", parameter=name, value=round(change, 2),
                threshold=f"change of {limit} or more",
                message=f"{name} changed by {change:+g} since the first stored measurement",
                source="measured", measured_at=history[-1][0],
            ))
    if too_short:
        events.append(MonitoringEvent(
            event_type="insufficient_history", severity="info", parameter=None, value=None,
            threshold="at least 2 measurements",
            message=f"Insufficient history for a trend: only one measurement of {', '.join(too_short)}",
            source="measured", measured_at=None,
        ))
    return events


def _data_events(parameters: Mapping[str, Parameter], config: dict, now: datetime) -> list[MonitoringEvent]:
    events = []
    unavailable = [n for n in config["expected"] if n in parameters and parameters[n].source == "unavailable"]
    missing = [n for n in config["expected"] if n in parameters and parameters[n].source == "imputed"]
    if unavailable:
        events.append(MonitoringEvent(
            event_type="unavailable", severity="info", parameter=None, value=None,
            threshold=None, message=f"Not recorded for this patient, so not checked: {', '.join(unavailable)}",
            source="unavailable", measured_at=None,
        ))
    if missing:
        events.append(MonitoringEvent(
            event_type="missing", severity="info", parameter=None, value=None, threshold=None,
            message=f"Missing in the latest record, so not checked: {', '.join(missing)}",
            source="imputed", measured_at=None,
        ))
    caveats: dict[str, list[str]] = {}
    for name, text in config.get("caveats", {}).items():
        parameter = parameters.get(name)
        if parameter is not None and parameter.source == "measured":
            caveats.setdefault(text, []).append(name)
    for text, names in caveats.items():  # one event per caveat text, naming every value it covers
        events.append(MonitoringEvent(event_type="caveat", severity="info", parameter=", ".join(names),
                                      value=None, threshold=None, message=f"{', '.join(names)}: {text}",
                                      source="measured", measured_at=parameters[names[0]].timestamp))

    dates = [p.timestamp for p in parameters.values() if p.source == "measured" and p.timestamp]
    if not dates:
        events.append(MonitoringEvent(
            event_type="undated", severity="info", parameter=None, value=None, threshold=None,
            message="The measurements have no dates, so it is unknown whether they are current",
            source="measured", measured_at=None,
        ))
    else:
        latest = max(dates)
        age_days = (now.replace(tzinfo=None) - latest.replace(tzinfo=None)).days
        if age_days > config["outdated_after_days"]:
            events.append(MonitoringEvent(
                event_type="outdated", severity="info", parameter=None, value=age_days,
                threshold=f"older than {config['outdated_after_days']} days",
                message=f"The latest measurement is {age_days} days old (dated {latest:%Y-%m-%d})",
                source="measured", measured_at=latest,
            ))
    return events


def check(
    parameters: Mapping[str, Parameter],
    history: Sequence[tuple[datetime | None, Mapping[str, Any]]],
    now: datetime,
    config_path: Path = CONFIG_PATH,
) -> list[MonitoringEvent]:
    """All events for one patient. `history` is (time, values) per stored record, oldest first."""
    config = load_config(config_path)
    return [
        *_threshold_events(parameters, config),
        *_history_events(history, config),
        *_data_events(parameters, config, now),
    ]
