"""PTB-XL ECG dataset: read, clean and validate the record metadata; read one waveform.

Only metadata is processed in Phase 2. Waveforms stay in files (Phase 5) and the
database stores their relative paths.
"""
from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from data_engineering.quality import QualityReport, count_missing, count_outside

METADATA_FILE = "ptbxl_database.csv"
STATEMENTS_FILE = "scp_statements.csv"

SUPERCLASSES = ("NORM", "MI", "STTC", "CD", "HYP")

# Published on the PTB-XL 1.0.3 page; used to check that labels are derived correctly.
EXPECTED_RECORDS = 21799
EXPECTED_PATIENTS = 18869
EXPECTED_SUPERCLASS_COUNTS = {"NORM": 9514, "MI": 5469, "STTC": 5235, "CD": 4898, "HYP": 2649}

# PTB-XL stores ages above 89 as 300 for privacy. They are stored as 90 plus a flag.
HIDDEN_AGE_VALUE = 300
HIDDEN_AGE_REPLACEMENT = 90

# PTB-XL codes sex the opposite way round to UCI (which uses 1 = male).
SEX_CODES = {0: "male", 1: "female"}

KEPT_COLUMNS = [
    "ecg_id", "patient_id", "sex", "age", "age_over_89", "height", "weight", "recorded_at",
    "scp_codes", "superclasses", "report", "validated_by_human", "strat_fold",
    "filename_lr", "filename_hr",
]


def read_raw(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_csv(folder / METADATA_FILE)
    statements = pd.read_csv(folder / STATEMENTS_FILE, index_col=0)
    return metadata, statements


def superclass_map(statements: pd.DataFrame) -> dict[str, str]:
    """Map each diagnostic SCP code to its superclass, e.g. IMI -> MI."""
    diagnostic = statements[statements["diagnostic"] == 1]
    return {str(code): str(name) for code, name in diagnostic["diagnostic_class"].items()}


def to_superclasses(scp_codes: dict[str, float], mapping: dict[str, str]) -> list[str]:
    """Superclasses of one record. As in the authors' example, likelihood is not used."""
    found = {mapping[code] for code in scp_codes if code in mapping}
    return [name for name in SUPERCLASSES if name in found]


def clean(metadata: pd.DataFrame, statements: pd.DataFrame) -> pd.DataFrame:
    data = metadata.copy()
    mapping = superclass_map(statements)

    data["ecg_id"] = data["ecg_id"].astype("int64")
    data["patient_id"] = data["patient_id"].astype("int64")
    data["strat_fold"] = data["strat_fold"].astype("int64")
    data["sex"] = data["sex"].map(SEX_CODES)

    data["age_over_89"] = data["age"] == HIDDEN_AGE_VALUE
    data["age"] = data["age"].mask(data["age_over_89"], HIDDEN_AGE_REPLACEMENT).astype("Int64")

    # Dates were shifted by the publishers, so they only give the order within one patient.
    data["recorded_at"] = pd.to_datetime(data["recording_date"], errors="raise")
    data["scp_codes"] = data["scp_codes"].map(ast.literal_eval)
    data["superclasses"] = data["scp_codes"].map(lambda codes: to_superclasses(codes, mapping))
    return data[KEPT_COLUMNS]


def validate(data: pd.DataFrame) -> QualityReport:
    report = QualityReport("ptbxl", len(data), count_missing(data))
    patients = int(data["patient_id"].nunique())
    superclass_counts = {
        name: int(data["superclasses"].map(lambda found, n=name: n in found).sum())
        for name in SUPERCLASSES
    }
    report.details.update(
        patients=patients,
        superclass_counts=superclass_counts,
        records_without_superclass=int((data["superclasses"].map(len) == 0).sum()),
        ages_over_89=int(data["age_over_89"].sum()),
        male_share=round(float((data["sex"] == "male").mean()), 3),
    )

    if data["ecg_id"].duplicated().any():
        report.errors.append("ecg_id is not unique")
    if data["sex"].isna().any():
        report.errors.append("sex has missing or unknown values")
    if (data.groupby("patient_id")["strat_fold"].nunique() > 1).any():
        report.errors.append("a patient appears in more than one fold (data leakage)")
    if count_outside(data["strat_fold"], 1, 10):
        report.errors.append("strat_fold has values outside 1-10")
    if count_outside(data["age"], 0, 120):
        report.errors.append("age has values outside 0-120")
    if data[["filename_lr", "filename_hr"]].isna().any().any():
        report.errors.append("waveform paths are missing")

    if (data.groupby("patient_id")["sex"].nunique() > 1).any():
        report.warnings.append("some patients have records with different sex values")
    if len(data) != EXPECTED_RECORDS or patients != EXPECTED_PATIENTS:
        report.warnings.append(
            f"expected {EXPECTED_RECORDS} records from {EXPECTED_PATIENTS} patients"
        )
    if superclass_counts != EXPECTED_SUPERCLASS_COUNTS:
        report.warnings.append(
            f"superclass counts differ from the published {EXPECTED_SUPERCLASS_COUNTS}"
        )
    return report


def build(folder: Path) -> tuple[pd.DataFrame, QualityReport]:
    """Read, clean and validate. Returns the clean table and its quality report."""
    data = clean(*read_raw(folder))
    return data, validate(data)


def read_waveform(record_path: Path) -> tuple[np.ndarray, int, list[str]]:
    """Read one WFDB record (path without extension).

    Returns the signal in millivolts (samples x leads), sampling rate in Hz and lead names.
    """
    import wfdb  # imported here because it is slow and only needed for waveforms

    signal, fields = wfdb.rdsamp(str(record_path))
    return signal.astype(np.float32), int(fields["fs"]), list(fields["sig_name"])
