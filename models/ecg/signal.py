"""ECG signal processing: filtering, heartbeats and signal quality.

Signals are arrays of samples x leads in millivolts.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt

LEADS = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
RATE = 100  # Hz
SAMPLES = 1000  # 10 seconds

# Quality limits. They find unusable recordings, they are not clinical limits.
FLAT_RANGE_MV = 0.01
BASELINE_JUMP_MV = 0.75  # 0.5 marked a third of the training ECGs
MIN_HEART_RATE = 25
MAX_HEART_RATE = 220


def bandpass(signal: np.ndarray, low: float, high: float, rate: float = RATE) -> np.ndarray:
    """Butterworth band-pass, run forwards and backwards so that it does not shift the waves."""
    sections = butter(3, [low, high], btype="bandpass", fs=rate, output="sos")
    return sosfiltfilt(sections, signal, axis=0)


def to_standard_length(signal: np.ndarray, rate: int) -> np.ndarray:
    """Resample to 100 Hz, then cut or zero-pad at the end to 10 seconds."""
    if rate != RATE:
        signal = resample_poly(signal, RATE, rate, axis=0)
    signal = signal[:SAMPLES]
    return np.pad(signal, ((0, SAMPLES - len(signal)), (0, 0)))


def preprocess(signal: np.ndarray, rate: int = RATE) -> np.ndarray:
    """Model input: 0.5-40 Hz, 1000 samples x 12 leads, still in millivolts.

    The 0.5 Hz lower limit removes slow baseline wander. Scaling per lead happens inside the
    model with training-set values: scaling each ECG by itself would erase the wave height,
    which is what defines hypertrophy (HYP).
    """
    return to_standard_length(bandpass(signal, 0.5, 40, rate), rate).astype(np.float32)


def detect_r_peaks(lead: np.ndarray, rate: int = RATE) -> np.ndarray:
    """R-peak positions in samples (with fractions), from one lead.

    Heartbeats are found as bursts of energy between 5 and 20 Hz, where the QRS complex is
    strongest and the P and T waves are weak.
    """
    qrs = bandpass(lead, 5, 20, rate)
    energy = uniform_filter1d(qrs**2, int(0.12 * rate))
    # The typical maximum of a 2-second window, so that one large beat does not hide the others.
    windows = np.array_split(energy, max(1, len(energy) // (2 * rate)))
    limit = 0.25 * float(np.median([window.max() for window in windows]))
    if limit < 1e-6:
        return np.array([])
    bursts, _ = find_peaks(energy, height=limit, distance=int(0.25 * rate))

    size = np.abs(qrs)
    reach = int(0.08 * rate)
    peaks = []
    for burst in bursts:
        start = max(0, burst - reach)
        top = start + int(np.argmax(size[start : burst + reach + 1]))
        shift = 0.0
        if 0 < top < len(size) - 1:
            # Fit a parabola: 100 Hz alone would round every beat to 10 ms.
            left, middle, right = size[top - 1 : top + 2]
            curve = left - 2 * middle + right
            if curve < 0:
                shift = float(np.clip(0.5 * (left - right) / curve, -0.5, 0.5))
        peaks.append(top + shift)
    return np.array(peaks)


@dataclass(frozen=True)
class Heartbeats:
    beats: int
    heart_rate: float | None = None  # beats per minute
    mean_rr_ms: float | None = None
    sdnn_ms: float | None = None  # standard deviation of the RR intervals
    rmssd_ms: float | None = None  # typical change from one RR interval to the next


def measure_heartbeats(signal: np.ndarray, rate: int = RATE) -> Heartbeats:
    """Heart rate and variability from lead II."""
    peaks = detect_r_peaks(signal[:, LEADS.index("II")], rate)
    if len(peaks) < 2:
        return Heartbeats(len(peaks))
    intervals = np.diff(peaks) / rate * 1000
    enough = len(intervals) >= 3
    return Heartbeats(
        beats=len(peaks),
        heart_rate=round(60000 / float(intervals.mean()), 1),
        mean_rr_ms=round(float(intervals.mean()), 1),
        sdnn_ms=round(float(intervals.std(ddof=1)), 1) if enough else None,
        rmssd_ms=round(float(np.sqrt(np.mean(np.diff(intervals) ** 2))), 1) if enough else None,
    )


def baseline_jump(signal: np.ndarray, rate: int = RATE) -> float:
    """Largest change of the baseline within 0.3 seconds, over all leads (mV)."""
    baseline = median_filter(signal, size=(int(0.6 * rate) + 1, 1), mode="nearest")
    step = int(0.3 * rate)
    return float(np.abs(baseline[step:] - baseline[:-step]).max())


def quality_issues(signal: np.ndarray, beats: Heartbeats, rate: int = RATE) -> list[str]:
    """Problems found in the UNFILTERED signal; empty if none."""
    issues = []
    windows = np.array_split(signal, max(1, len(signal) // (2 * rate)))
    if min(np.ptp(window, axis=0).min() for window in windows) < FLAT_RANGE_MV:
        issues.append("flat_lead")
    if beats.heart_rate is None or beats.heart_rate < MIN_HEART_RATE:
        issues.append("too_few_beats")
    elif beats.heart_rate > MAX_HEART_RATE:
        issues.append("too_many_beats")
    if baseline_jump(signal, rate) > BASELINE_JUMP_MV:
        issues.append("baseline_jump")
    return issues
