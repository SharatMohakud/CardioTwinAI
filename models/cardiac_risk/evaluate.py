"""Metrics for the risk models."""
from __future__ import annotations

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

THRESHOLD = 0.5
BOOTSTRAP_SAMPLES = 2000


def roc_auc(target: np.ndarray, probability: np.ndarray) -> float:
    """ROC-AUC from ranks; NaN if only one class is present."""
    positives = int(target.sum())
    negatives = len(target) - positives
    if not positives or not negatives:
        return float("nan")
    ranks = rankdata(probability)[target == 1].sum()
    return float((ranks - positives * (positives + 1) / 2) / (positives * negatives))


def bootstrap_auc_interval(
    target: np.ndarray, probability: np.ndarray, seed: int, samples: int = BOOTSTRAP_SAMPLES
) -> list[float] | None:
    """95% interval from resampling the test rows. It ignores uncertainty from training."""
    if len(np.unique(target)) < 2:
        return None
    rng = np.random.default_rng(seed)
    rows = rng.integers(0, len(target), (samples, len(target)))
    scores = [roc_auc(target[chosen], probability[chosen]) for chosen in rows]
    return [round(float(limit), 3) for limit in np.nanpercentile(scores, [2.5, 97.5])]


def evaluate(target: np.ndarray, probability: np.ndarray, seed: int) -> dict[str, object]:
    predicted = (probability >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(target, predicted, labels=[0, 1]).ravel()
    values = {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall": recall_score(target, predicted, zero_division=0),
        "f1": f1_score(target, predicted, zero_division=0),
        "roc_auc": roc_auc(target, probability),
        "brier": brier_score_loss(target, probability, pos_label=1),
    }
    return {
        "records": len(target),
        "with_disease": int(target.sum()),
        **{name: None if np.isnan(value) else round(float(value), 3) for name, value in values.items()},
        "roc_auc_95ci": bootstrap_auc_interval(target, probability, seed),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
