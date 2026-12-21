"""Evaluate the saved ECG model once on fold 10 and write the report files.

Nothing is chosen here: the weights and decision thresholds come from training (folds 1-9).

Run:  python -m models.ecg.evaluate
"""
from __future__ import annotations

import json
import logging
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    RocCurveDisplay,
    f1_score,
    multilabel_confusion_matrix,
    precision_score,
    recall_score,
)

from config import get_settings, setup_logging
from config.settings import PROJECT_ROOT
from data_engineering.ptbxl import SUPERCLASSES
from data_engineering.splits import SEED
from models.cardiac_risk.evaluate import roc_auc
from models.ecg.dataset import labelled, load_records
from models.ecg.predict import load_model
from models.ecg.train import ARTIFACT_DIR, CARD_FILE, class_auc, predict

logger = logging.getLogger("cardiotwin.ecg")

REPORT_DIR = PROJECT_ROOT / "docs" / "model_evaluation"
AGE_BANDS = {"under 40": (0, 40), "40-54": (40, 55), "55-69": (55, 70), "70 and over": (70, 200)}
BOOTSTRAP_SAMPLES = 1000


def macro(values: dict[str, float]) -> float:
    return float(np.nanmean(list(values.values())))


def rounded(values: dict[str, float]) -> dict[str, float | None]:
    return {name: None if np.isnan(value) else round(value, 3) for name, value in values.items()}


def patient_bootstrap(
    labels: np.ndarray, scores: np.ndarray, patients: np.ndarray
) -> dict[str, list[float]]:
    """95% intervals from resampling patients, because one patient can have several ECGs."""
    rng = np.random.default_rng(SEED)
    rows_of = list(pd.Series(np.arange(len(patients))).groupby(patients).indices.values())
    results = []
    for _ in range(BOOTSTRAP_SAMPLES):
        chosen = rng.integers(0, len(rows_of), len(rows_of))
        rows = np.concatenate([rows_of[i] for i in chosen])
        found = class_auc(labels[rows], scores[rows])
        results.append([*found.values(), macro(found)])
    limits = np.nanpercentile(results, [2.5, 97.5], axis=0).round(3)
    return {name: limits[:, i].tolist() for i, name in enumerate([*SUPERCLASSES, "macro"])}


def age_report(
    test: pd.DataFrame, labels: np.ndarray, scores: np.ndarray, predicted: np.ndarray
) -> dict[str, object]:
    """Is the model recognising disease, or mostly old age?"""
    age = test["age"].to_numpy(float)
    normal = labels[:, SUPERCLASSES.index("NORM")] == 1
    norm_score = scores[:, SUPERCLASSES.index("NORM")]
    diseases = [i for i, name in enumerate(SUPERCLASSES) if name != "NORM"]
    only_normal = normal & (labels[:, diseases].sum(axis=1) == 0)
    any_disease = predicted[:, diseases].any(axis=1)

    # What age alone could achieve: a high age points to disease, a low age to NORM.
    age_only = {
        name: roc_auc(labels[:, i], -age if name == "NORM" else age)
        for i, name in enumerate(SUPERCLASSES)
    }
    bands = {}
    for band, (low, high) in AGE_BANDS.items():
        rows = (age >= low) & (age < high)
        found = class_auc(labels[rows], scores[rows])
        bands[band] = {
            "records": int(rows.sum()),
            "positives": {n: int(labels[rows, i].sum()) for i, n in enumerate(SUPERCLASSES)},
            "auc": rounded(found),
            "macro_auc": round(macro(found), 3),
            "median_norm_probability_of_normal_ecgs": round(
                float(np.median(norm_score[rows & normal])), 3
            ),
            "only_normal_ecgs": int((rows & only_normal).sum()),
            "share_of_them_given_a_disease_class": round(
                float(any_disease[rows & only_normal].mean()), 3
            ),
        }
    normal_only = spearmanr(age[normal], norm_score[normal])
    return {
        "age_alone_auc": {**rounded(age_only), "macro": round(macro(age_only), 3)},
        "bands": bands,
        "mean_macro_auc_within_bands": round(
            float(np.mean([band["macro_auc"] for band in bands.values()])), 3
        ),
        "age_vs_norm_probability_in_normal_ecgs_spearman": round(float(normal_only.statistic), 3),
    }


def heart_rate_check(records: pd.DataFrame) -> dict[str, object]:
    """Compare the calculated heart rate with the cardiologists' rhythm statements (all folds)."""
    codes = records["scp_codes"]
    result = {}
    for code, meaning in (("SBRAD", "slow"), ("SR", "normal rhythm"), ("STACH", "fast")):
        rates = records.loc[codes.map(lambda found, c=code: c in found), "heart_rate"].dropna()
        result[code] = {
            "meaning": meaning,
            "records": len(rates),
            "median_heart_rate": round(float(rates.median()), 1),
            "percentiles_5_95": [round(float(v), 1) for v in rates.quantile([0.05, 0.95])],
        }
    return result


def plot_results(
    labels: np.ndarray, scores: np.ndarray, confusion: np.ndarray, age: dict, history: list[dict]
) -> None:
    _, axes = plt.subplots(1, 3, figsize=(18, 5))
    for i, name in enumerate(SUPERCLASSES):
        RocCurveDisplay.from_predictions(labels[:, i], scores[:, i], name=name, ax=axes[0])
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set(title="ROC curves, fold 10", xlabel="false positive rate", ylabel="true positive rate")

    bands = pd.DataFrame({band: values["auc"] for band, values in age["bands"].items()}).T
    bands.astype(float).plot.bar(ax=axes[1], rot=0, width=0.8)
    axes[1].set(title="ROC-AUC by age band, fold 10", ylim=(0.5, 1), xlabel="age")
    axes[1].legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)

    epochs = pd.DataFrame(history)
    axes[2].plot(epochs["epoch"], epochs["val_macro_auc"], marker="o", label="fold 9 macro ROC-AUC")
    axes[2].set(title="Training", xlabel="epoch", ylabel="fold 9 macro ROC-AUC")
    loss = axes[2].twinx()
    loss.plot(epochs["epoch"], epochs["train_loss"], color="tab:gray", label="training loss")
    loss.set_ylabel("training loss (grey)")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "ecg_results.png", dpi=110)
    plt.close()

    _, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    for ax, name, counts in zip(axes, SUPERCLASSES, confusion):
        ax.imshow(counts, cmap="Blues")
        for row in range(2):
            for column in range(2):
                dark = counts[row, column] > counts.max() / 2
                ax.text(column, row, counts[row, column], ha="center", va="center",
                        color="white" if dark else "black")
        ax.set(title=name, xticks=[0, 1], yticks=[0, 1], xlabel="predicted", ylabel="actual")
        ax.set_xticklabels(["no", "yes"])
        ax.set_yticklabels(["no", "yes"])
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "ecg_confusion.png", dpi=110)
    plt.close()


def main() -> int:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        signals, records = load_records()
        model, card = load_model()
    except (FileNotFoundError, RuntimeError) as exc:
        logger.error("%s", exc)
        return 1

    test = labelled(records, "test")
    labels = test[list(SUPERCLASSES)].to_numpy()
    scores = predict(model, signals, test)
    limits = np.array([card["thresholds"][name] for name in SUPERCLASSES])
    predicted = (scores >= limits).astype(int)
    confusion = multilabel_confusion_matrix(labels, predicted)
    auc = class_auc(labels, scores)
    intervals = patient_bootstrap(labels, scores, test["patient_id"].to_numpy())

    classes = {}
    for i, name in enumerate(SUPERCLASSES):
        (tn, fp), (fn, tp) = confusion[i].tolist()
        classes[name] = {
            "positives": int(labels[:, i].sum()),
            "roc_auc": round(auc[name], 3),
            "roc_auc_95ci": intervals[name],
            "threshold": card["thresholds"][name],
            "precision": round(float(precision_score(labels[:, i], predicted[:, i])), 3),
            "recall": round(float(recall_score(labels[:, i], predicted[:, i])), 3),
            "f1": round(float(f1_score(labels[:, i], predicted[:, i])), 3),
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        }
    def normal_and_disease(classes: np.ndarray) -> int:
        normal = classes[:, SUPERCLASSES.index("NORM")] == 1
        return int((normal & (classes.sum(axis=1) > 1)).sum())

    poor = (test["quality_issues"] != "").to_numpy()
    results = {
        "records": len(test),
        "patients": int(test["patient_id"].nunique()),
        "macro_auc": round(macro(auc), 3),
        "macro_auc_95ci": intervals["macro"],
        "macro_f1": round(float(np.mean([row["f1"] for row in classes.values()])), 3),
        "classes": classes,
        "records_with_no_predicted_class": int((predicted.sum(axis=1) == 0).sum()),
        "all_classes_correct": round(float((predicted == labels).all(axis=1).mean()), 3),
        "norm_together_with_a_disease": {
            "predicted": normal_and_disease(predicted),
            "labelled": normal_and_disease(labels),
        },
        "macro_auc_by_quality": {
            label: {"records": int(rows.sum()), "macro_auc": round(macro(class_auc(labels[rows], scores[rows])), 3)}
            for label, rows in (("ok", ~poor), ("poor", poor))
        },
    }
    age = age_report(test, labels, scores, predicted)
    issues = records["quality_issues"].str.split().explode().dropna().value_counts()
    metrics = {
        "test": results,
        "age": age,
        "heart_rate_check": heart_rate_check(records),
        "quality_issues_all_records": {name: int(count) for name, count in issues.items()},
    }
    card["test"] = {key: results[key] for key in ("records", "macro_auc", "macro_auc_95ci", "macro_f1")}
    card["test"]["auc"] = {name: row["roc_auc"] for name, row in classes.items()}

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot_results(labels, scores, confusion, age, card["training"]["history"])
    for path, content in (
        (REPORT_DIR / "ecg_metrics.json", metrics),
        (REPORT_DIR / "ecg_model_card.json", card),  # committed copy
        (ARTIFACT_DIR / CARD_FILE, card),
    ):
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("fold 10: macro ROC-AUC %s %s", results["macro_auc"], results["macro_auc_95ci"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
