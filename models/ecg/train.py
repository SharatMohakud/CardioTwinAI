"""Train the ECG model on folds 1-8, with early stopping on fold 9.

Fold 10 (test) is not used here; see models/ecg/evaluate.py.

Run:  python -m models.ecg.train --smoke    (1 epoch, 200 records, nothing is saved)
      python -m models.ecg.train
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader

from config import get_settings, setup_logging
from config.settings import PROJECT_ROOT
from data_engineering.ptbxl import SUPERCLASSES
from data_engineering.sources import PTBXL
from data_engineering.splits import SEED
from models.cardiac_risk.evaluate import roc_auc
from models.ecg.dataset import EcgDataset, labelled, load_records
from models.ecg.network import EcgNet

logger = logging.getLogger("cardiotwin.ecg")

MODEL_NAME = "ecg_cnn_5_blocks"
MODEL_VERSION = "1.0.0"
ARTIFACT_DIR = PROJECT_ROOT / "models" / "ecg" / "artifacts"
WEIGHTS_FILE = "ecg_model.pt"
CARD_FILE = "model_card.json"

BATCH = 128
LEARNING_RATE = 2e-3
WEIGHT_DECAY = 1e-2
MAX_EPOCHS = 25
PATIENCE = 5  # epochs without a better fold 9 score before stopping


def class_auc(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {name: roc_auc(labels[:, i], scores[:, i]) for i, name in enumerate(SUPERCLASSES)}


def lead_scaling(signals: np.ndarray, rows: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and standard deviation per lead over the given (training) rows."""
    total = np.zeros(signals.shape[1])
    squares = np.zeros(signals.shape[1])
    for part in np.array_split(np.sort(rows), max(1, len(rows) // 500)):
        block = np.asarray(signals[part], dtype=np.float64)
        total += block.sum(axis=(0, 2))
        squares += (block**2).sum(axis=(0, 2))
    count = len(rows) * signals.shape[2]
    mean = total / count
    std = np.sqrt(squares / count - mean**2)
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)


@torch.no_grad()
def predict(model: EcgNet, signals: np.ndarray, records: pd.DataFrame) -> np.ndarray:
    """Probabilities, records x classes."""
    model.eval()
    loader = DataLoader(EcgDataset(signals, records), batch_size=256)
    return np.concatenate([torch.sigmoid(model(batch)).numpy() for batch, _ in loader])


def best_thresholds(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Per class, the probability limit with the highest F1 on the validation fold."""
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    return {
        name: float(grid[np.argmax([f1_score(labels[:, i], scores[:, i] >= t) for t in grid])])
        for i, name in enumerate(SUPERCLASSES)
    }


def fit(
    model: EcgNet, signals: np.ndarray, train: pd.DataFrame, val: pd.DataFrame, epochs: int
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    """Returns the weights of the best epoch and the history of all epochs."""
    order = torch.Generator().manual_seed(SEED)
    loader = DataLoader(
        EcgDataset(signals, train), batch_size=BATCH, shuffle=True, generator=order, drop_last=True
    )
    # No class weights: they would distort the probabilities. Uneven classes are handled by a
    # separate decision threshold per class, chosen on fold 9.
    loss_function = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.3, patience=1
    )
    val_labels = val[list(SUPERCLASSES)].to_numpy()
    best_score, best_epoch, best_weights, history = -1.0, 0, {}, []
    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        losses = []
        for batch, labels in loader:
            optimizer.zero_grad()
            loss = loss_function(model(batch), labels)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        score = float(np.mean(list(class_auc(val_labels, predict(model, signals, val)).values())))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(losses)), 4),
                "val_macro_auc": round(score, 4),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": round(time.perf_counter() - started, 1),
            }
        )
        logger.info("%s", history[-1])
        scheduler.step(score)
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            logger.info("no improvement for %d epochs, stopping", PATIENCE)
            break
    return best_weights, history


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="quick check, nothing is saved")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))

    try:
        signals, records = load_records()
    except FileNotFoundError as exc:
        logger.error("%s. Run python -m models.ecg.dataset first.", exc)
        return 1
    train, val = labelled(records, "train"), labelled(records, "val")
    if args.smoke:
        train, val = train.sample(200, random_state=SEED), val.sample(200, random_state=SEED)
    logger.info("training on %d records, validating on %d", len(train), len(val))

    model = EcgNet()
    model.set_scaling(*lead_scaling(signals, train.index.to_numpy()))
    weights, history = fit(model, signals, train, val, 1 if args.smoke else MAX_EPOCHS)
    if args.smoke:
        return 0

    model.load_state_dict(weights)
    val_labels, val_scores = val[list(SUPERCLASSES)].to_numpy(), predict(model, signals, val)
    aucs = class_auc(val_labels, val_scores)
    card = {
        "model_name": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "intended_use": "Research and education only. Not a diagnostic tool.",
        "classes": list(SUPERCLASSES),
        "thresholds": best_thresholds(val_labels, val_scores),
        "input": "12 leads, 10 s at 100 Hz, 0.5-40 Hz band-pass, mV",
        "parameters": sum(p.numel() for p in model.parameters()),
        "data": {
            "dataset": PTBXL.name,
            "version": PTBXL.version,
            "train_folds": "1-8",
            "validation_fold": 9,
            "test_fold": 10,
            "train_records": len(train),
            "validation_records": len(val),
        },
        "training": {
            "seed": SEED,
            "batch": BATCH,
            "optimizer": f"AdamW, learning rate {LEARNING_RATE}, weight decay {WEIGHT_DECAY}",
            "best_epoch": max(history, key=lambda row: row["val_macro_auc"])["epoch"],
            "minutes": round(sum(row["seconds"] for row in history) / 60, 1),
            "history": history,
        },
        "validation": {
            "macro_auc": round(float(np.mean(list(aucs.values()))), 3),
            "auc": {name: round(value, 3) for name, value in aucs.items()},
        },
        "libraries": {"torch": torch.__version__},
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(weights, ARTIFACT_DIR / WEIGHTS_FILE)
    (ARTIFACT_DIR / CARD_FILE).write_text(json.dumps(card, indent=2) + "\n", encoding="utf-8")
    logger.info("saved %s, validation %s", WEIGHTS_FILE, card["validation"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
