"""Registry of the public datasets used by CardioTwin AI.

Only metadata and a few sample ECGs are downloaded here. All waveforms (large) come in Phase 5.
Licences, counts and limitations are documented in docs/DATASETS.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class RemoteFile:
    """One file to download. `max_bytes` guards against an unexpected response."""

    url: str
    filename: str
    max_bytes: int


@dataclass(frozen=True)
class DatasetSource:
    key: str
    name: str
    version: str
    licence: str
    homepage: str
    files: tuple[RemoteFile, ...]
    checksum_file: str | None = None


_MB = 1024 * 1024
_PTBXL_BASE = "https://physionet.org/files/ptb-xl/1.0.3"

HEART_DISEASE = DatasetSource(
    key="heart_disease",
    name="UCI Heart Disease",
    version="1988",
    licence="CC BY 4.0",
    homepage="https://archive.ics.uci.edu/dataset/45/heart+disease",
    files=(
        RemoteFile(
            "https://archive.ics.uci.edu/static/public/45/heart+disease.zip",
            "heart_disease.zip",
            5 * _MB,
        ),
    ),
)

PTBXL = DatasetSource(
    key="ptbxl",
    name="PTB-XL",
    version="1.0.3",
    licence="CC BY 4.0",
    homepage="https://physionet.org/content/ptb-xl/1.0.3/",
    files=(
        RemoteFile(f"{_PTBXL_BASE}/SHA256SUMS.txt", "SHA256SUMS.txt", 20 * _MB),
        RemoteFile(f"{_PTBXL_BASE}/ptbxl_database.csv", "ptbxl_database.csv", 20 * _MB),
        RemoteFile(f"{_PTBXL_BASE}/scp_statements.csv", "scp_statements.csv", 1 * _MB),
    ),
    checksum_file="SHA256SUMS.txt",
)

DATASETS = {source.key: source for source in (HEART_DISEASE, PTBXL)}

MAX_ECG_SAMPLES = 20

# PhysioNet's own copy on AWS, about five times faster for many small files. Files are checked
# against the checksum list from physionet.org.
PTBXL_MIRROR = "https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3"


def ecg_sample_source(paths: list[str]) -> DatasetSource:
    """A few PTB-XL waveforms for plotting. `paths` are record paths without extension."""
    if len(paths) > MAX_ECG_SAMPLES:
        raise ValueError(f"at most {MAX_ECG_SAMPLES} sample ECGs")
    files = [
        RemoteFile(f"{_PTBXL_BASE}/{path}.{extension}", f"{path}.{extension}", _MB)
        for path in paths
        for extension in ("hea", "dat")
    ]
    return replace(PTBXL, files=(PTBXL.files[0], *files))
