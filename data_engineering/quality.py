"""Small data-quality report shared by the dataset pipelines."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd


class DataQualityError(ValueError):
    """The data breaks a rule that must hold before it can be used."""


@dataclass
class QualityReport:
    """`errors` block loading. `warnings` are reported and documented."""

    dataset: str
    rows: int
    missing: dict[str, int] = field(default_factory=dict)
    details: dict[str, object] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def raise_on_errors(self) -> None:
        if self.errors:
            raise DataQualityError(f"{self.dataset}: " + "; ".join(self.errors))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def count_missing(frame: pd.DataFrame) -> dict[str, int]:
    counts = frame.isna().sum()
    return {str(name): int(value) for name, value in counts.items() if value > 0}


def count_outside(series: pd.Series, low: float, high: float) -> int:
    """Number of present values outside [low, high]."""
    present = series.dropna()
    return int((~present.between(low, high)).sum())
