"""Phase 3 tests for the feature variants and preprocessing. All rows are synthetic."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_engineering.features import (
    FORBIDDEN_COLUMNS,
    VARIANTS,
    build_feature_pipeline,
    select_features,
)
from tests.synthetic import clinical_table

MOSTLY_MISSING = {"st_slope", "major_vessels", "thal"}


@pytest.fixture
def data() -> pd.DataFrame:
    return clinical_table()


def halves(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    return features.iloc[::2], features.iloc[1::2]


@pytest.mark.parametrize("variant", VARIANTS)
def test_target_site_and_ids_are_never_features(variant, data) -> None:
    features, target = select_features(data, variant)
    output = build_feature_pipeline(variant).fit_transform(features)
    assert not FORBIDDEN_COLUMNS & set(features.columns)
    assert not [name for name in output if any(word in name for word in FORBIDDEN_COLUMNS)]
    assert set(target.unique()) == {0, 1}


@pytest.mark.parametrize("variant", ["main", "main_no_flag"])
def test_main_variants_exclude_mostly_missing_features(variant, data) -> None:
    features, _ = select_features(data, variant)
    output = build_feature_pipeline(variant).fit_transform(features)
    assert len(features) == len(data) and features.shape[1] == 10
    assert not [name for name in output if any(word in name for word in MOSTLY_MISSING)]


def test_only_main_has_the_cholesterol_flag(data) -> None:
    flagged = {}
    for variant in VARIANTS:
        features, _ = select_features(data, variant)
        names = build_feature_pipeline(variant).fit(features).get_feature_names_out()
        flagged[variant] = "missingindicator_cholesterol" in names
    assert flagged == {"main": True, "main_no_flag": False, "cleveland": False}


def test_cleveland_variant_has_all_13_features_from_one_site(data) -> None:
    features, _ = select_features(data, "cleveland")
    assert features.shape == ((data["site"] == "cleveland").sum(), 13)
    assert features.index.str.startswith("cleveland").all()


@pytest.mark.parametrize("variant", VARIANTS)
def test_train_and_test_get_the_same_complete_columns(variant, data) -> None:
    train, test = halves(select_features(data, variant)[0])
    pipeline = build_feature_pipeline(variant).fit(train)
    left, right = pipeline.transform(train), pipeline.transform(test)
    assert list(left.columns) == list(right.columns)
    assert not left.isna().any().any() and not right.isna().any().any()


def test_columns_do_not_depend_on_the_training_rows(data) -> None:
    features, _ = select_features(data, "main")
    # No missing cholesterol and only one chest pain type in training.
    narrow = features[features["cholesterol"].notna() & (features["chest_pain_type"] == 4)]
    fitted = build_feature_pipeline("main").fit(narrow).transform(features)
    assert list(fitted.columns) == list(build_feature_pipeline("main").fit_transform(features))


def test_statistics_come_from_training_rows_only(data) -> None:
    train, test = halves(select_features(data, "main")[0])
    changed = test.assign(age=test["age"] + 1000)
    pipeline = build_feature_pipeline("main").fit(train)
    pipeline.transform(changed)
    numeric = pipeline.named_steps["features"].named_transformers_["numeric"]
    assert numeric["impute"].statistics_[0] == train["age"].median()
    assert numeric["scale"].mean_[0] == pytest.approx(train["age"].mean())


def test_missing_cholesterol_is_imputed_and_flagged(data) -> None:
    features, _ = select_features(data, "main")
    output = build_feature_pipeline("main").fit_transform(features)
    np.testing.assert_array_equal(
        output["missingindicator_cholesterol"].astype(bool), features["cholesterol"].isna()
    )


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown feature variant"):
        build_feature_pipeline("everything")
