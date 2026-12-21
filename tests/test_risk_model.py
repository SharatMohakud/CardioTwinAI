"""Phase 4 tests. Most use a small model trained on synthetic rows.

The tests marked `trained` check the real saved model. They are skipped on a computer
where `python -m models.cardiac_risk.train` has not been run.
"""
from __future__ import annotations

import joblib
import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sqlalchemy.exc import SQLAlchemyError

from data_engineering.features import select_features
from models.cardiac_risk import predict, train
from models.cardiac_risk.evaluate import evaluate, roc_auc
from models.cardiac_risk.explain import feature_contributions, source_feature
from models.cardiac_risk.predict import ModelNotTrainedError, RiskInputError, predict_risk
from tests.synthetic import clinical_table

PATIENT = {"age": 58, "sex": "male", "chest_pain_type": 4}
FULL_PATIENT = {
    **PATIENT, "resting_bp": 145, "cholesterol": 250, "max_heart_rate": 120, "st_depression": 1.8,
    "fasting_blood_sugar_high": False, "resting_ecg": 1, "exercise_angina": True,
}
trained = pytest.mark.skipif(not predict.MODEL_PATH.exists(), reason="risk model not trained here")


def fit(name: str, variant: str = "main"):
    features, target = select_features(clinical_table(), variant)
    return train.make_pipeline(variant, clone(train.MODELS[name][0])).fit(features, target), features


@pytest.fixture(params=["main", "main_no_flag"])
def model_path(request, tmp_path):
    pipeline, features = fit("logistic_regression", request.param)
    background = pipeline.named_steps["preprocess"].transform(features).astype(float).mean()
    card = {
        "model_name": "synthetic", "model_version": "0", "threshold": 0.5,
        "features": list(features.columns),
    }
    path = tmp_path / "model.joblib"
    joblib.dump({"pipeline": pipeline, "background": background, "card": card}, path)
    return path


def test_result_is_complete_and_repeatable(model_path) -> None:
    result = predict_risk(FULL_PATIENT, model_path)
    assert 0 <= result.probability <= 1
    assert result == predict_risk(FULL_PATIENT, model_path)
    assert result.predicted_label == ("heart_disease" if result.probability >= 0.5 else "no_heart_disease")
    assert result.source == "predicted" and "not a measurement or a diagnosis" in result.disclaimer
    sizes = [abs(item.contribution) for item in result.top_features]
    assert len(sizes) == 5 and sizes == sorted(sizes, reverse=True)
    assert result.imputed_features == []
    shown = {item.feature: item.value for item in result.top_features}
    assert all(value == FULL_PATIENT[name] for name, value in shown.items())
    assert shown.get("exercise_angina", True) is True


def test_optional_features_can_be_missing(model_path) -> None:
    result = predict_risk({**PATIENT, "cholesterol": None}, model_path)
    assert set(result.imputed_features) == set(FULL_PATIENT) - set(PATIENT)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"site": "cleveland"}, "site: unknown feature"),
        ({"age": 400}, "age: .*less than or equal to 120"),
        ({"cholesterol": 0}, "cholesterol: .*greater than or equal to 50"),
        ({"resting_bp": float("nan")}, "resting_bp: "),
        ({"chest_pain_type": 9}, "chest_pain_type: "),
        ({"sex": "unknown"}, "sex: "),
        ({"max_heart_rate": "fast"}, "max_heart_rate: "),
    ],
)
def test_bad_input_raises_a_clear_error(model_path, change, message) -> None:
    with pytest.raises(RiskInputError, match=message):
        predict_risk({**FULL_PATIENT, **change}, model_path)


@pytest.mark.parametrize("missing", ["age", "sex", "chest_pain_type"])
def test_required_features(model_path, missing) -> None:
    incomplete = {name: value for name, value in FULL_PATIENT.items() if name != missing}
    with pytest.raises(RiskInputError, match=f"{missing}: Field required"):
        predict_risk(incomplete, model_path)


def test_non_dictionary_input(model_path) -> None:
    with pytest.raises(RiskInputError, match="must be a dictionary"):
        predict_risk([1, 2, 3], model_path)


def test_missing_model_file_is_explained(tmp_path) -> None:
    with pytest.raises(ModelNotTrainedError, match="models.cardiac_risk.train"):
        predict_risk(PATIENT, tmp_path / "none.joblib")


@pytest.mark.parametrize("name", train.MODELS)
def test_contributions_add_up_to_the_prediction(name) -> None:
    pipeline, features = fit(name)
    background = pipeline.named_steps["preprocess"].transform(features).astype(float).mean()
    rows = features.iloc[:20]
    total = feature_contributions(pipeline, rows, background).sum(axis=1).to_numpy()
    output = pipeline.predict_proba(rows)[:, 1]
    if name != "random_forest":  # the other models add up in log-odds
        output = np.log(output / (1 - output))
    # The constant starting value cancels out when rows are compared with the first one.
    np.testing.assert_allclose(total - total[0], output - output[0], atol=1e-3)


def test_source_feature() -> None:
    names = ["cholesterol", "resting_bp", "resting_ecg"]
    assert source_feature("missingindicator_cholesterol", names) == "cholesterol"
    assert source_feature("resting_ecg_2.0", names) == "resting_ecg"
    with pytest.raises(ValueError, match="no source feature"):
        source_feature("site", names)


def test_cv_folds_keep_duplicates_together() -> None:
    data = clinical_table()
    data["duplicate_group"] = np.arange(len(data))
    first, copy = data.index[data["record_id"].isin(["cleveland-0008", "cleveland-9999"])]
    data.loc[copy, "duplicate_group"] = data.loc[first, "duplicate_group"]
    for fit_rows, score_rows in train.cv_folds(data, data["record_id"]):
        assert not set(fit_rows) & set(score_rows)
        assert (first in score_rows) == (copy in score_rows)


def test_metrics() -> None:
    target = np.array([0, 0, 1, 1, 1])
    probability = np.array([0.2, 0.6, 0.6, 0.9, 0.3])
    assert roc_auc(target, probability) == pytest.approx(roc_auc_score(target, probability))
    result = evaluate(target, probability, seed=0)
    assert result["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 2}
    assert result["recall"] == 0.667
    one_class = evaluate(np.array([1, 1]), np.array([0.4, 0.8]), seed=0)
    assert one_class["roc_auc"] is None and one_class["roc_auc_95ci"] is None


@trained
def test_saved_model_predicts() -> None:
    first, second = predict_risk(PATIENT), predict_risk(PATIENT)
    assert first == second and 0 <= first.probability <= 1


@trained
def test_test_auc_is_above_the_floor() -> None:
    """A sanity floor, recomputed from the database. Never lower it to make this pass."""
    try:
        data, _ = train.load_data()
    except (SQLAlchemyError, FileNotFoundError) as exc:
        pytest.skip(f"real data not available: {type(exc).__name__}")
    bundle = predict.load_model()
    chosen = train.variant_data(data, bundle["card"]["variant"])
    probability = bundle["pipeline"].predict_proba(chosen.test)[:, 1]
    score = roc_auc(chosen.test_target.to_numpy(), probability)
    assert score > 0.75
    assert score == pytest.approx(bundle["card"]["test"]["roc_auc"], abs=0.001)
