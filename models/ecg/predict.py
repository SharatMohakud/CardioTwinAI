"""Analyse one ECG recording with the saved model.

    from models.ecg.predict import analyze_ecg
    analyze_ecg(1)                      # a PTB-XL record id
    analyze_ecg("folder/my_recording")  # a WFDB record (.hea + .dat)
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict

from config import get_settings
from data_engineering.ptbxl import read_waveform
from models.cardiac_risk.predict import ModelNotTrainedError
from models.ecg.network import EcgNet
from models.ecg.signal import LEADS, measure_heartbeats, preprocess, quality_issues
from models.ecg.train import ARTIFACT_DIR, CARD_FILE, WEIGHTS_FILE

MIN_SECONDS = 5
DISCLAIMER = (
    "Research and educational prototype. The classes are model predictions, not a diagnosis. "
    "Do not use them for medical decisions."
)


class EcgInputError(ValueError):
    """The recording cannot be found, read or used."""


class HeartRateVariability(BaseModel):
    beats: int
    mean_rr_ms: float | None
    sdnn_ms: float | None
    rmssd_ms: float | None
    note: str = "From about 10 seconds only; not comparable with 5-minute or 24-hour values."


class SignalQuality(BaseModel):
    status: Literal["ok", "poor"]
    issues: list[str]


class ECGResult(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    record: str
    probabilities: dict[str, float]  # predicted by the model
    predicted_classes: list[str]  # can be several, or none
    heart_rate_bpm: float | None  # calculated from the signal
    hrv: HeartRateVariability  # calculated from the signal
    quality: SignalQuality
    model_name: str
    model_version: str
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=2)
def load_model(folder: Path = ARTIFACT_DIR) -> tuple[EcgNet, dict[str, Any]]:
    if not (folder / WEIGHTS_FILE).exists():
        raise ModelNotTrainedError(f"{WEIGHTS_FILE} not found; run: python -m models.ecg.train")
    model = EcgNet()
    # weights_only: the file can hold numbers but cannot run code
    model.load_state_dict(torch.load(folder / WEIGHTS_FILE, weights_only=True))
    model.eval()
    return model, json.loads((folder / CARD_FILE).read_text(encoding="utf-8"))


def _record_path(record: int | str | Path) -> Path:
    if isinstance(record, bool) or not isinstance(record, (int, str, Path)):
        raise EcgInputError("give a PTB-XL record id or the path of a WFDB record")
    if isinstance(record, int):
        name = f"records100/{record // 1000 * 1000:05d}/{record:05d}_lr"
        path = get_settings().data_dir / "raw" / "ptbxl" / name
    else:
        path = Path(record)
        if path.suffix in (".hea", ".dat"):
            path = path.with_suffix("")
    if not path.with_name(path.name + ".hea").exists():
        raise EcgInputError(f"ECG record not found: {record}")
    return path


def read_ecg(record: int | str | Path) -> tuple[np.ndarray, int]:
    """Signal in mV with the 12 standard leads in model order, and the sampling rate."""
    path = _record_path(record)
    try:
        signal, rate, names = read_waveform(path)
    except (OSError, ValueError) as exc:
        raise EcgInputError(f"cannot read ECG record {record}: {exc}") from exc
    positions = {name.upper(): i for i, name in enumerate(names)}
    missing = [lead for lead in LEADS if lead not in positions]
    if missing:
        raise EcgInputError(f"missing leads: {', '.join(missing)}")
    if len(signal) < MIN_SECONDS * rate:
        raise EcgInputError(f"the recording is shorter than {MIN_SECONDS} seconds")
    signal = signal[:, [positions[lead] for lead in LEADS]]
    if not np.isfinite(signal).all():
        raise EcgInputError("the recording has missing samples")
    return signal, rate


def analyze_ecg(record: int | str | Path, model_folder: Path = ARTIFACT_DIR) -> ECGResult:
    """Class probabilities, heart rate, variability and signal quality of one 12-lead ECG.

    The first 10 seconds are used.
    """
    signal, rate = read_ecg(record)
    return analyze_signal(signal, rate, str(record), model_folder)


def check_signal(signal: np.ndarray, rate: int) -> np.ndarray:
    """A signal of shape (samples, 12) in mV, leads in the standard order of LEADS, as float32."""
    if not isinstance(rate, int) or isinstance(rate, bool) or not 50 <= rate <= 2000:
        raise EcgInputError("the sampling rate must be a whole number of Hz between 50 and 2000")
    if signal.ndim != 2 or len(LEADS) not in signal.shape:
        raise EcgInputError(f"expected an array of shape (samples, {len(LEADS)}), got {signal.shape}")
    if signal.shape[1] != len(LEADS):
        signal = signal.T
    if len(signal) < MIN_SECONDS * rate:
        raise EcgInputError(f"the recording is shorter than {MIN_SECONDS} seconds")
    if not np.issubdtype(signal.dtype, np.number) or not np.isfinite(signal).all():
        raise EcgInputError("the recording has missing or non-numeric samples")
    return signal.astype(np.float32)


def analyze_signal(
    signal: np.ndarray, rate: int, record: str = "upload", model_folder: Path = ARTIFACT_DIR
) -> ECGResult:
    """As analyze_ecg, for a signal already in memory (shape (samples, 12), mV, LEADS order)."""
    signal = check_signal(np.asarray(signal), rate)
    model, card = load_model(model_folder)
    signal = signal[: 10 * rate]
    beats = measure_heartbeats(signal, rate)
    issues = quality_issues(signal, beats, rate)
    with torch.no_grad():
        output = torch.sigmoid(model(torch.from_numpy(preprocess(signal, rate).T[None])))[0]
    probabilities = {name: round(float(p), 4) for name, p in zip(card["classes"], output)}
    return ECGResult(
        record=record,
        probabilities=probabilities,
        predicted_classes=[n for n, p in probabilities.items() if p >= card["thresholds"][n]],
        heart_rate_bpm=beats.heart_rate,
        hrv=HeartRateVariability(
            beats=beats.beats,
            mean_rr_ms=beats.mean_rr_ms,
            sdnn_ms=beats.sdnn_ms,
            rmssd_ms=beats.rmssd_ms,
        ),
        quality=SignalQuality(status="poor" if issues else "ok", issues=issues),
        model_name=card["model_name"],
        model_version=card["model_version"],
    )


if __name__ == "__main__":
    chosen = sys.argv[1] if len(sys.argv) > 1 else "1"
    result = analyze_ecg(int(chosen) if chosen.isdigit() else chosen)
    print(json.dumps(result.model_dump(), indent=2))
