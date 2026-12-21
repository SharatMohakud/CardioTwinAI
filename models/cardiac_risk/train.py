"""Train, compare, explain and save the cardiac risk models.

Everything is chosen by cross-validation on the training rows. The test rows are used once,
at the end, to report the result; no choice depends on them.

Run:  python -m models.cardiac_risk.train              (full run, about a minute)
      python -m models.cardiac_risk.train --cv-only    (tuning only, test rows not used)
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import RocCurveDisplay
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sqlalchemy.exc import SQLAlchemyError
from xgboost import XGBClassifier

from config import get_settings, setup_logging
from config.settings import PROJECT_ROOT
from data_engineering.download import sha256_of
from data_engineering.features import VARIANTS, build_feature_pipeline, select_features
from data_engineering.sources import HEART_DISEASE
from data_engineering.splits import SEED, check_no_leakage
from database.queries import clinical_frame
from database.session import session_scope
from models.cardiac_risk.evaluate import THRESHOLD, evaluate, roc_auc
from models.cardiac_risk.explain import column_contributions

logger = logging.getLogger("cardiotwin.risk")

MODEL_VERSION = "1.0.0"
ARTIFACT_DIR = PROJECT_ROOT / "models" / "cardiac_risk" / "artifacts"
REPORT_DIR = PROJECT_ROOT / "docs" / "model_evaluation"
FOLDS = 5
JOBS = max(1, (os.cpu_count() or 2) // 2)  # leaves half the cores for other programs

# name -> (model, small grid). Every random step has a fixed seed.
MODELS = {
    "logistic_regression": (
        LogisticRegression(max_iter=2000),
        {"C": [0.01, 0.03, 0.1, 0.3, 1, 10]},
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=SEED),
        {"max_depth": [4, 8, None], "min_samples_leaf": [1, 5, 10]},
    ),
    "gradient_boosting": (
        GradientBoostingClassifier(subsample=0.8, random_state=SEED),
        {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
    ),
    "xgboost": (
        XGBClassifier(subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=1),
        {"n_estimators": [100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
    ),
}
SCORING = ["roc_auc", "recall", "neg_brier_score"]


@dataclass
class VariantData:
    train: pd.DataFrame
    train_target: pd.Series
    test: pd.DataFrame
    test_target: pd.Series


def load_data() -> tuple[pd.DataFrame, Path]:
    """Clinical records with their frozen Phase 3 split, indexed later by record_id."""
    path = get_settings().data_dir / "processed" / "splits" / "heart_disease_split.csv"
    split = pd.read_csv(path)
    check_no_leakage(split, "duplicate_group")
    with session_scope() as session:
        data = clinical_frame(session)
    if set(split["record_id"]) != set(data["record_id"]):
        raise ValueError("the split file does not match the database; run scripts/make_splits.py")
    columns = ["record_id", "duplicate_group", "split"]
    return data.merge(split[columns], on="record_id", validate="one_to_one"), path


def variant_data(data: pd.DataFrame, variant: str) -> VariantData:
    train = select_features(data[data["split"] == "train"], variant)
    test = select_features(data[data["split"] == "test"], variant)
    return VariantData(*train, *test)


def cv_folds(data: pd.DataFrame, record_ids: pd.Index) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds stratified by site and target, with duplicate rows kept together."""
    rows = data.set_index("record_id").loc[record_ids]
    strata = rows["site"] + "|" + rows["has_disease"].astype(str)
    splitter = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=SEED)
    return list(splitter.split(rows, strata, rows["duplicate_group"]))


def make_pipeline(variant: str, model) -> Pipeline:
    return Pipeline([("preprocess", build_feature_pipeline(variant)), ("model", model)])


def tune(data: pd.DataFrame, variant: str) -> dict[str, GridSearchCV]:
    """Tune every model on the training rows of one variant."""
    chosen = variant_data(data, variant)
    folds = cv_folds(data, chosen.train.index)
    searches = {}
    for name, (model, grid) in MODELS.items():
        search = GridSearchCV(
            make_pipeline(variant, model),
            {f"model__{key}": values for key, values in grid.items()},
            scoring=SCORING,
            refit="roc_auc",
            cv=folds,
            n_jobs=JOBS,
            error_score="raise",
        )
        searches[name] = search.fit(chosen.train, chosen.train_target)
        logger.info("%s / %s: CV %s", variant, name, cv_summary(search))
    return searches


def cv_summary(search: GridSearchCV) -> dict[str, object]:
    best, results = search.best_index_, search.cv_results_
    return {
        "roc_auc": round(float(results["mean_test_roc_auc"][best]), 3),
        "roc_auc_sd": round(float(results["std_test_roc_auc"][best]), 3),
        "recall": round(float(results["mean_test_recall"][best]), 3),
        "brier": round(float(-results["mean_test_neg_brier_score"][best]), 3),
        "params": {k.removeprefix("model__"): v for k, v in search.best_params_.items()},
    }


def left_out_site_auc(data: pd.DataFrame, variant: str, search: GridSearchCV) -> dict[str, float]:
    """Train on three sites, score the fourth. Training rows only.

    Settings come from the tuning above, which saw all sites, so this is slightly optimistic.
    """
    chosen = variant_data(data, variant)
    sites = data.set_index("record_id")["site"].loc[chosen.train.index]
    scores = {}
    for site in sorted(sites.unique()):
        inside = (sites == site).to_numpy()
        model = sklearn.base.clone(search.best_estimator_)
        model.fit(chosen.train[~inside], chosen.train_target[~inside])
        probability = model.predict_proba(chosen.train[inside])[:, 1]
        scores[site] = round(roc_auc(chosen.train_target[inside].to_numpy(), probability), 3)
    scores["mean"] = round(float(np.mean(list(scores.values()))), 3)
    return scores


def save_figure(name: str) -> None:
    plt.tight_layout()
    plt.savefig(REPORT_DIR / f"{name}.png", dpi=110)
    plt.close()


def plot_test_results(probabilities: dict[str, np.ndarray], target: np.ndarray) -> None:
    _, (left, right) = plt.subplots(1, 2, figsize=(12, 5))
    for name, probability in probabilities.items():
        RocCurveDisplay.from_predictions(target, probability, name=name, ax=left)
        observed, predicted = calibration_curve(target, probability, n_bins=6, strategy="quantile")
        right.plot(predicted, observed, marker="o", label=name)
    left.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    left.set_title("ROC curve, main variant, test rows")
    right.plot([0, 1], [0, 1], "k--", linewidth=0.8, label="perfect")
    right.set(title="Calibration, 6 equal-sized groups", xlabel="mean predicted probability",
              ylabel="share with disease")
    right.legend()
    save_figure("roc_and_calibration")


def explain(searches: dict[str, GridSearchCV], chosen: VariantData) -> dict[str, object]:
    """Coefficients, permutation importance and SHAP for the main variant."""
    import shap

    linear = searches["logistic_regression"].best_estimator_
    names = linear.named_steps["preprocess"].get_feature_names_out()
    coefficients = pd.Series(linear.named_steps["model"].coef_[0], names).sort_values()
    coefficients.plot.barh(figsize=(8, 6), title="Logistic regression coefficients (scaled inputs)")
    save_figure("logistic_coefficients")

    importance = {}
    for name, search in searches.items():
        result = permutation_importance(
            search.best_estimator_, chosen.test, chosen.test_target,
            scoring="roc_auc", n_repeats=20, random_state=SEED, n_jobs=JOBS,
        )
        importance[name] = pd.Series(result.importances_mean, chosen.test.columns)
    table = pd.DataFrame(importance)
    table = table.loc[table.mean(axis=1).sort_values().index]
    table.plot.barh(figsize=(9, 7), width=0.8, title="Drop in test ROC-AUC when a feature is shuffled")
    save_figure("permutation_importance")

    for name in ("random_forest", "gradient_boosting", "xgboost"):
        pipeline = searches[name].best_estimator_
        transformed = pipeline.named_steps["preprocess"].transform(chosen.test).astype(float)
        values = column_contributions(pipeline, chosen.test, transformed.mean())
        shap.summary_plot(values.to_numpy(), transformed, show=False, rng=np.random.default_rng(SEED))
        plt.title(f"SHAP values, {name}, test rows")
        save_figure(f"shap_{name}")
    return {
        "logistic_coefficients": coefficients.round(3).to_dict(),
        "permutation_importance": table.round(4).to_dict(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-only", action="store_true", help="do not use the test rows")
    args = parser.parse_args()
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        data, split_path = load_data()
    except FileNotFoundError as exc:
        logger.error("%s. Run scripts/make_splits.py first.", exc)
        return 1
    except SQLAlchemyError as exc:
        logger.error("database error: %s", getattr(exc, "orig", None) or type(exc).__name__)
        return 1

    # --- choices: training rows only ---
    searches = {variant: tune(data, variant) for variant in VARIANTS}
    cv = {v: {name: cv_summary(s) for name, s in found.items()} for v, found in searches.items()}
    winner = max(searches["main"], key=lambda name: searches["main"][name].best_score_)
    left_out = {
        variant: {n: left_out_site_auc(data, variant, s) for n, s in searches[variant].items()}
        for variant in ("main", "main_no_flag")
    }
    # The rule set in Phase 3: keep the flag only if its gain carries over to unseen sites.
    gain_cv = searches["main"][winner].best_score_ - searches["main_no_flag"][winner].best_score_
    gain_left_out = left_out["main"][winner]["mean"] - left_out["main_no_flag"][winner]["mean"]
    variant = "main" if gain_cv > 0 and gain_left_out > 0 else "main_no_flag"
    selection = {
        "winner": winner,
        "variant": variant,
        "flag_gain_cv_roc_auc": round(float(gain_cv), 4),
        "flag_gain_left_out_sites_roc_auc": round(float(gain_left_out), 4),
    }
    logger.info("left-out sites: %s", json.dumps(left_out))
    logger.info("selection: %s", selection)
    if args.cv_only:
        return 0

    # --- report: test rows, used only from here on ---
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    test, probabilities = {}, {}
    for name in VARIANTS:
        chosen = variant_data(data, name)
        probabilities[name] = {
            model: search.predict_proba(chosen.test)[:, 1]
            for model, search in searches[name].items()
        }
        test[name] = {
            model: evaluate(chosen.test_target.to_numpy(), probability, SEED)
            for model, probability in probabilities[name].items()
        }

    main_data = variant_data(data, "main")
    sites = data.set_index("record_id")["site"].loc[main_data.test.index].to_numpy()
    target = main_data.test_target.to_numpy()
    per_site = {
        name: {
            site: evaluate(target[sites == site], probabilities[name][winner][sites == site], SEED)
            for site in np.unique(sites)
        }
        for name in ("main", "main_no_flag")
    }
    plot_test_results(probabilities["main"], target)
    explanations = explain(searches["main"], main_data)

    pipeline = searches[variant][winner].best_estimator_
    saved = variant_data(data, variant)
    background = pipeline.named_steps["preprocess"].transform(saved.train).astype(float).mean()
    card = {
        "model_name": winner,
        "model_version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "intended_use": "Research and education only. Not a diagnostic tool.",
        "target": "has_disease (UCI num > 0)",
        "threshold": THRESHOLD,
        "variant": variant,
        "features": list(saved.train.columns),
        "params": cv[variant][winner]["params"],
        "data": {
            "dataset": HEART_DISEASE.name,
            "version": HEART_DISEASE.version,
            "split_seed": SEED,
            "split_sha256": sha256_of(split_path),
            "train_records": len(saved.train),
            "test_records": len(saved.test),
        },
        "selection": selection,
        "cv": cv[variant][winner],
        "test": test[variant][winner],
        "libraries": {"scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": pipeline, "background": background, "card": card}
    joblib.dump(bundle, ARTIFACT_DIR / "risk_model.joblib")
    metrics = {
        "selection": selection, "cv": cv, "left_out_sites": left_out,
        "test": test, "per_site": per_site, "explanations": explanations,
    }
    for path, content in (
        (ARTIFACT_DIR / "model_card.json", card),
        (REPORT_DIR / "model_card.json", card),  # committed copy
        (REPORT_DIR / "metrics.json", metrics),
    ):
        path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    logger.info("saved %s (%s), test ROC-AUC %s", winner, variant, card["test"]["roc_auc"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
