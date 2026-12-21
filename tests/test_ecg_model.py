"""Phase 5 tests. Signals are synthetic unless a test is marked `real`.

`real` tests need the downloaded waveforms and the trained model, and are skipped without them.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
import wfdb
from sqlalchemy.exc import SQLAlchemyError

from config import get_settings
from data_engineering.ptbxl import SUPERCLASSES
from models.cardiac_risk.predict import ModelNotTrainedError
from models.ecg import predict, train
from models.ecg.dataset import EcgDataset, cache_folder, labelled, load_records
from models.ecg.network import EcgNet
from models.ecg.predict import EcgInputError, analyze_ecg
from models.ecg.signal import LEADS, bandpass, measure_heartbeats, preprocess, quality_issues

RECORD_1 = get_settings().data_dir / "raw" / "ptbxl" / "records100" / "00000" / "00001_lr.dat"
real = pytest.mark.skipif(
    not (RECORD_1.exists() and (train.ARTIFACT_DIR / train.WEIGHTS_FILE).exists()),
    reason="ECG waveforms or trained ECG model not available here",
)


def synthetic_ecg(bpm: float, rate: int = 100, seconds: int = 10, noise: float = 0.02):
    """12 leads with P, QRS and T waves at a fixed heart rate, plus noise and slow wander."""
    rng = np.random.default_rng(0)
    time = np.arange(seconds * rate) / rate
    lead = np.zeros_like(time)
    for beat in np.arange(0.4, seconds, 60 / bpm):
        for shift, height, width in ((-0.16, 0.1, 0.025), (0, 1.0, 0.012), (0.25, 0.3, 0.05)):
            lead += height * np.exp(-((time - beat - shift) ** 2) / (2 * width**2))
    signal = np.outer(lead, np.linspace(0.6, 1.4, len(LEADS)))
    signal += 0.1 * np.sin(2 * np.pi * 0.2 * time)[:, None]
    return (signal + rng.normal(0, noise, signal.shape)).astype(np.float32)


# --- signal processing ------------------------------------------------------


def test_filter_removes_noise_and_wander_but_keeps_the_wave() -> None:
    time = np.arange(1000) / 100
    wave = np.sin(2 * np.pi * 5 * time)
    unwanted = 0.5 * np.sin(2 * np.pi * 47 * time) + 0.8 * np.sin(2 * np.pi * 0.1 * time)
    filtered = bandpass(wave + unwanted, 0.5, 40)
    middle = slice(100, -100)
    before, after = np.std(unwanted[middle]), np.std((filtered - wave)[middle])
    assert after < 0.3 * before


@pytest.mark.parametrize("bpm", [40, 60, 75, 110, 160])
def test_heart_rate_of_a_known_signal(bpm) -> None:
    beats = measure_heartbeats(synthetic_ecg(bpm))
    assert beats.heart_rate == pytest.approx(bpm, abs=2)
    assert beats.sdnn_ms < 10 and beats.rmssd_ms < 15  # perfectly regular apart from noise


def test_heart_rate_at_500_hz() -> None:
    beats = measure_heartbeats(synthetic_ecg(75, rate=500), 500)
    assert beats.heart_rate == pytest.approx(75, abs=1)


def test_preprocess_gives_the_standard_shape() -> None:
    assert preprocess(synthetic_ecg(70)).shape == (1000, 12)
    assert preprocess(synthetic_ecg(70, rate=500), 500).shape == (1000, 12)
    short = preprocess(synthetic_ecg(70, seconds=6))
    assert short.shape == (1000, 12) and short.dtype == np.float32 and not short[600:].any()


def issues(signal: np.ndarray) -> list[str]:
    return quality_issues(signal, measure_heartbeats(signal))


def test_quality_issues() -> None:
    good = synthetic_ecg(70)
    assert issues(good) == []
    flat = good.copy()
    flat[:, 4] = 0
    assert issues(flat) == ["flat_lead"]
    jump = good.copy()
    jump[900:] += 1.0  # like ECG 96
    assert "baseline_jump" in issues(jump)
    assert issues(np.zeros((1000, 12))) == ["flat_lead", "too_few_beats"]


# --- model ------------------------------------------------------------------


def test_model_gives_one_output_per_class() -> None:
    assert EcgNet()(torch.zeros(3, 12, 1000)).shape == (3, len(SUPERCLASSES))


def test_model_can_learn_one_batch() -> None:
    torch.manual_seed(0)
    model = EcgNet(dropout=0)
    signals = torch.randn(16, 12, 1000)
    labels = torch.randint(0, 2, (16, 5)).float()
    optimizer = torch.optim.Adam(model.parameters(), 3e-3)
    for _ in range(40):
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(signals), labels)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.02


def small_records() -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(0)
    labels = pd.DataFrame(rng.integers(0, 2, (40, 5)), columns=list(SUPERCLASSES))
    labels.iloc[0] = 0
    return rng.normal(2, 3, (40, 12, 1000)).astype(np.float32), labels.assign(split="train")


def test_dataset_follows_the_table_and_leaves_out_unlabelled_records() -> None:
    signals, records = small_records()
    chosen = labelled(records, "train").iloc[5:8]
    assert 0 not in labelled(records, "train").index
    signal, label = EcgDataset(signals, chosen)[1]
    np.testing.assert_array_equal(signal, signals[chosen.index[1]])
    np.testing.assert_array_equal(label, chosen.iloc[1][list(SUPERCLASSES)].astype(float))


def test_scaling_uses_only_the_given_rows() -> None:
    signals, _ = small_records()
    rows = np.arange(10)
    mean, std = train.lead_scaling(signals, rows)
    np.testing.assert_allclose(mean, signals[rows].mean(axis=(0, 2)), rtol=1e-4)
    np.testing.assert_allclose(std, signals[rows].std(axis=(0, 2)), rtol=1e-4)


# --- analyze_ecg ------------------------------------------------------------


@pytest.fixture
def model_folder(tmp_path):
    torch.manual_seed(0)
    torch.save(EcgNet().state_dict(), tmp_path / train.WEIGHTS_FILE)
    card = {
        "model_name": "untrained", "model_version": "0", "classes": list(SUPERCLASSES),
        "thresholds": dict.fromkeys(SUPERCLASSES, 0.0),
    }
    (tmp_path / train.CARD_FILE).write_text(json.dumps(card))
    return tmp_path


def write_record(folder, signal: np.ndarray, leads: list[str], rate: int = 100) -> str:
    wfdb.wrsamp(
        "demo", fs=rate, units=["mV"] * len(leads), sig_name=leads,
        p_signal=signal.astype(float), fmt=["16"] * len(leads), write_dir=str(folder),
    )
    return str(folder / "demo")


def test_analyze_ecg_result(model_folder) -> None:
    path = write_record(model_folder, synthetic_ecg(75), list(LEADS))
    result = analyze_ecg(path, model_folder)
    assert list(result.probabilities) == list(SUPERCLASSES)
    assert all(0 <= p <= 1 for p in result.probabilities.values())
    assert result.predicted_classes == list(SUPERCLASSES)  # every threshold is 0 here
    assert result.heart_rate_bpm == pytest.approx(75, abs=2)
    assert result.quality.status == "ok"
    assert result.probabilities == analyze_ecg(path + ".hea", model_folder).probabilities


def test_analyze_ecg_sorts_the_leads(model_folder) -> None:
    signal = synthetic_ecg(75)
    expected = analyze_ecg(write_record(model_folder, signal, list(LEADS)), model_folder)
    path = write_record(model_folder, signal[:, ::-1], [name.lower() for name in LEADS[::-1]])
    assert analyze_ecg(path, model_folder).probabilities == pytest.approx(
        expected.probabilities, abs=1e-3
    )


def test_analyze_ecg_rejects_bad_input(model_folder) -> None:
    with pytest.raises(EcgInputError, match="not found"):
        analyze_ecg(999999, model_folder)
    with pytest.raises(EcgInputError, match="record id or the path"):
        analyze_ecg(None, model_folder)
    path = write_record(model_folder, synthetic_ecg(75)[:, :3], ["I", "II", "III"])
    with pytest.raises(EcgInputError, match="missing leads: AVR"):
        analyze_ecg(path, model_folder)
    path = write_record(model_folder, synthetic_ecg(75, seconds=3), list(LEADS))
    with pytest.raises(EcgInputError, match="shorter than 5 seconds"):
        analyze_ecg(path, model_folder)


def test_missing_model_is_explained(model_folder, tmp_path_factory) -> None:
    path = write_record(model_folder, synthetic_ecg(75), list(LEADS))
    with pytest.raises(ModelNotTrainedError, match="models.ecg.train"):
        analyze_ecg(path, tmp_path_factory.mktemp("empty"))


@real
def test_analyze_ecg_on_a_real_record() -> None:
    result = analyze_ecg(1)
    assert all(0 <= p <= 1 for p in result.probabilities.values())
    assert result == analyze_ecg(1)
    assert result.model_name == train.MODEL_NAME
    assert 30 < result.heart_rate_bpm < 200


@real
def test_no_patient_is_in_two_splits_and_cache_matches_single_records() -> None:
    if not (cache_folder() / "index.csv").exists():
        pytest.skip("prepared ECG signals not available here")
    try:
        signals, records = load_records()
    except SQLAlchemyError as exc:
        pytest.skip(f"database not available: {type(exc).__name__}")
    used = pd.concat([labelled(records, name) for name in ("train", "val", "test")])
    assert (used.groupby("patient_id")["split"].nunique() == 1).all()
    assert used["ecg_id"].is_unique
    signal, rate = predict.read_ecg(int(records["ecg_id"].iloc[-1]))
    np.testing.assert_allclose(signals[len(records) - 1], preprocess(signal, rate).T, atol=1e-6)
