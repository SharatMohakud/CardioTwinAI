"""UCI Heart Disease: read the four processed site files, clean and validate them.

No imputation or scaling happens here. That belongs after the train/test split
(Phase 3), otherwise test data would leak into training.
"""
from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from data_engineering.quality import QualityReport, count_missing, count_outside

ARCHIVE_NAME = "heart_disease.zip"

SITE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungary": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va_long_beach": "processed.va.data",
}

EXPECTED_ROWS = {"cleveland": 303, "hungary": 294, "switzerland": 123, "va_long_beach": 200}

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
INTEGER_COLUMNS = [name for name in COLUMNS if name != "oldpeak"]

ALLOWED_VALUES = {
    "sex": {0, 1},
    "cp": {1, 2, 3, 4},
    "fbs": {0, 1},
    "restecg": {0, 1, 2},
    "exang": {0, 1},
    "slope": {1, 2, 3},
    "ca": {0, 1, 2, 3},
    "thal": {3, 6, 7},
    "num": {0, 1, 2, 3, 4},
}

# Wide plausibility limits: they catch broken files, they are not clinical thresholds.
PLAUSIBLE_RANGES = {
    "age": (18, 120),
    "trestbps": (50, 260),
    "chol": (50, 700),
    "thalach": (40, 250),
    "oldpeak": (-5, 10),
}

# A blood pressure or cholesterol of 0 is impossible in a living patient, so it means "missing".
ZERO_MEANS_MISSING = ["trestbps", "chol"]


def read_raw(folder: Path) -> pd.DataFrame:
    """Read the four site files from the downloaded archive into one table."""
    frames = []
    with zipfile.ZipFile(folder / ARCHIVE_NAME) as archive:
        for site, member in SITE_FILES.items():
            frame = pd.read_csv(
                io.BytesIO(archive.read(member)),
                header=None,
                names=COLUMNS,
                index_col=False,
                na_values=["?", "-9", "-9.0"],
                skipinitialspace=True,
            )
            frame.insert(0, "site", site)
            # The processed files have no patient id, so the row number identifies a record.
            frame.insert(0, "external_id", [f"{site}-{i:04d}" for i in range(1, len(frame) + 1)])
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Fix types, turn impossible zeros into missing values, add the target and a duplicate flag."""
    data = raw.copy()
    for column in COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="raise")
    for column in ZERO_MEANS_MISSING:
        data[column] = data[column].mask(data[column] == 0)
    for column in INTEGER_COLUMNS:
        data[column] = data[column].astype("Int64")

    # num: 0 = no disease, 1-4 = disease present (as defined by the dataset authors)
    data["has_disease"] = (data["num"] > 0).astype("boolean")
    # Kept, not dropped: without patient ids a repeat cannot be proven to be the same person.
    # Phase 3 must keep flagged rows and their originals in the same split.
    data["is_duplicate"] = data.duplicated(subset=["site", *COLUMNS], keep="first")
    return data


def validate(data: pd.DataFrame, raw: pd.DataFrame | None = None) -> QualityReport:
    report = QualityReport("heart_disease", len(data), count_missing(data))
    rows_per_site = {str(k): int(v) for k, v in data["site"].value_counts().items()}
    report.details["rows_per_site"] = rows_per_site
    report.details["has_disease"] = int(data["has_disease"].sum())
    report.details["duplicates_flagged"] = int(data["is_duplicate"].sum())
    if raw is not None:
        report.details["zeros_set_to_missing"] = {
            column: int((raw[column] == 0).sum()) for column in ZERO_MEANS_MISSING
        }

    if data["external_id"].duplicated().any():
        report.errors.append("external_id is not unique")
    for column in ("age", "sex", "num"):
        if data[column].isna().any():
            report.errors.append(f"{column} has missing values")
    for column, allowed in ALLOWED_VALUES.items():
        unexpected = set(data[column].dropna().astype(int)) - allowed
        if unexpected:
            report.errors.append(f"{column} has unexpected values {sorted(unexpected)}")
    for column, (low, high) in PLAUSIBLE_RANGES.items():
        outside = count_outside(data[column], low, high)
        if outside:
            report.errors.append(f"{column} has {outside} values outside {low}-{high}")
    if rows_per_site != EXPECTED_ROWS:
        report.warnings.append(f"row counts differ from the expected {EXPECTED_ROWS}")
    if data["is_duplicate"].any():
        report.warnings.append(f"{int(data['is_duplicate'].sum())} exact duplicate rows flagged")
    return report


def build(folder: Path) -> tuple[pd.DataFrame, QualityReport]:
    """Read, clean and validate. Returns the clean table and its quality report."""
    raw = read_raw(folder)
    data = clean(raw)
    return data, validate(data, raw)
