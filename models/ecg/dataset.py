"""Prepared PTB-XL signals: one large array on disk plus an index file.

data/processed/ecg/signals_100hz.npy   float32, records x 12 leads x 1000 samples, filtered, mV
data/processed/ecg/index.csv           one line per row of the array: ecg_id, path_100hz
                                       (the same relative path as in the database), heart rate,
                                       variability and quality

One array is used instead of 21,799 small files because it can be read in random order
without loading all of it into memory.

Run:  python -m models.ecg.dataset
"""
from __future__ import annotations

import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from config import get_settings, setup_logging
from data_engineering.ptbxl import SUPERCLASSES, read_waveform
from data_engineering.splits import split_ecg
from database.queries import ecg_frame
from database.session import session_scope
from models.ecg.signal import (
    LEADS,
    RATE,
    SAMPLES,
    baseline_jump,
    measure_heartbeats,
    preprocess,
    quality_issues,
)

logger = logging.getLogger("cardiotwin.ecg")
CHUNK = 200
WORKERS = 4


def cache_folder() -> Path:
    return get_settings().data_dir / "processed" / "ecg"


def _prepare_chunk(folder: Path, paths: list[str]) -> tuple[np.ndarray, list[dict]]:
    signals, rows = [], []
    for path in paths:
        signal, rate, leads = read_waveform(folder / path)
        if signal.shape != (SAMPLES, len(LEADS)) or rate != RATE or np.isnan(signal).any():
            raise ValueError(f"unexpected signal in {path}: {signal.shape}, {rate} Hz")
        if tuple(name.upper() for name in leads) != LEADS:
            raise ValueError(f"unexpected lead order in {path}: {leads}")
        beats = measure_heartbeats(signal)
        rows.append(
            {
                **asdict(beats),
                "baseline_jump_mv": round(baseline_jump(signal), 3),
                "quality_issues": " ".join(quality_issues(signal, beats)),
            }
        )
        signals.append(preprocess(signal).T)
    return np.stack(signals), rows


def _write_signals(path: Path, raw: Path, paths: list[str]) -> list[dict]:
    """Fill the array file chunk by chunk and return the measurements per record."""
    array = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float32, shape=(len(paths), len(LEADS), SAMPLES)
    )
    chunks = [paths[start : start + CHUNK] for start in range(0, len(paths), CHUNK)]
    rows: list[dict] = []
    with ProcessPoolExecutor(WORKERS) as pool:
        for signals, measured in pool.map(_prepare_chunk, [raw] * len(chunks), chunks):
            array[len(rows) : len(rows) + len(signals)] = signals
            rows.extend(measured)
    array.flush()
    return rows


def build_cache() -> pd.DataFrame:
    """Filter every record and measure its heartbeats and quality."""
    with session_scope() as session:
        records = ecg_frame(session)[["ecg_id", "path_100hz"]]
    folder = cache_folder()
    folder.mkdir(parents=True, exist_ok=True)
    partial = folder / "signals_100hz.part.npy"
    raw = get_settings().data_dir / "raw" / "ptbxl"
    rows = _write_signals(partial, raw, records["path_100hz"].tolist())
    partial.replace(folder / "signals_100hz.npy")
    index = pd.concat([records, pd.DataFrame(rows)], axis=1)
    index.to_csv(folder / "index.csv", index=False, encoding="utf-8")
    return index


def load_records() -> tuple[np.ndarray, pd.DataFrame]:
    """The signal array (left on disk) and one matching row of labels per signal."""
    folder = cache_folder()
    index = pd.read_csv(folder / "index.csv")
    index["quality_issues"] = index["quality_issues"].fillna("")
    with session_scope() as session:
        records = ecg_frame(session)
    records["split"] = split_ecg(records)["split"]
    if not records["ecg_id"].equals(index["ecg_id"]):
        raise ValueError("the ECG cache does not match the database; run models.ecg.dataset")
    records = records.join(index.drop(columns=["ecg_id", "path_100hz"]))
    for name in SUPERCLASSES:
        records[name] = records["superclasses"].map(lambda found, n=name: n in found).astype(int)
    return np.load(folder / "signals_100hz.npy", mmap_mode="r"), records


def labelled(records: pd.DataFrame, split: str) -> pd.DataFrame:
    """Records of one split that have at least one superclass.

    Records without one (411 of 21,799) only carry rhythm or form statements. "None of the five"
    is not a confirmed finding, so they are left out of training and scoring.
    """
    has_class = records[list(SUPERCLASSES)].sum(axis=1) > 0
    return records[(records["split"] == split) & has_class]


class EcgDataset(Dataset):
    """Signals and the five 0/1 labels for the given rows of the array."""

    def __init__(self, signals: np.ndarray, records: pd.DataFrame) -> None:
        self.signals = signals
        self.rows = records.index.to_numpy()
        self.labels = records[list(SUPERCLASSES)].to_numpy(np.float32)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        signal = np.array(self.signals[self.rows[item]])  # copy from disk
        return torch.from_numpy(signal), torch.from_numpy(self.labels[item])


def main() -> int:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        index = build_cache()
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s. Run scripts/download_ecg_100hz.py first.", exc)
        return 1
    issues = index["quality_issues"].str.split().explode().value_counts().to_dict()
    logger.info("prepared %d ECGs, quality issues: %s", len(index), issues)
    return 0


if __name__ == "__main__":
    sys.exit(main())
