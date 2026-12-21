"""Feature variants and preprocessing for the UCI risk models.

`build_feature_pipeline` returns an UNFITTED pipeline. Fit it on training rows only:
medians, most frequent values and scaling must never be learned from test rows.
The reasons for each variant are in docs/DATASETS.md, "Phase 3 decisions".
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "has_disease"

# Never features: identifiers, the target and its source, and the hospital.
FORBIDDEN_COLUMNS = frozenset({"record_id", "site", "is_duplicate", "diagnosis_num", TARGET})

NUMERIC = ("age", "resting_bp", "cholesterol", "max_heart_rate", "st_depression")
# Categories are fixed here so that the output columns do not depend on the training rows.
CATEGORIES: dict[str, list] = {
    "sex": ["female", "male"],
    "chest_pain_type": [1.0, 2.0, 3.0, 4.0],
    "fasting_blood_sugar_high": [0.0, 1.0],
    "resting_ecg": [0.0, 1.0, 2.0],
    "exercise_angina": [0.0, 1.0],
    "st_slope": [1.0, 2.0, 3.0],
    "thal": [3.0, 6.0, 7.0],
}
COMMON_CATEGORICAL = (
    "sex", "chest_pain_type", "fasting_blood_sugar_high", "resting_ecg", "exercise_angina",
)


@dataclass(frozen=True)
class FeatureVariant:
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    missing_flags: tuple[str, ...] = ()
    site: str | None = None  # use rows from this site only

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]


VARIANTS = {
    # All sites, without the three features that are mostly missing outside Cleveland.
    "main": FeatureVariant(NUMERIC, COMMON_CATEGORICAL, missing_flags=("cholesterol",)),
    # The same without the flag, to measure how much the flag only reveals the hospital.
    "main_no_flag": FeatureVariant(NUMERIC, COMMON_CATEGORICAL),
    # One hospital, all 13 features. Cholesterol is complete there, so it needs no flag.
    "cleveland": FeatureVariant(
        (*NUMERIC, "major_vessels"), (*COMMON_CATEGORICAL, "st_slope", "thal"), site="cleveland"
    ),
}


def get_variant(name: str) -> FeatureVariant:
    if name not in VARIANTS:
        raise ValueError(f"unknown feature variant {name!r}; choose from {sorted(VARIANTS)}")
    return VARIANTS[name]


def select_features(data: pd.DataFrame, variant: str) -> tuple[pd.DataFrame, pd.Series]:
    """Rows and columns of one variant as (features, target), indexed by record_id."""
    chosen = get_variant(variant)
    rows = data if chosen.site is None else data[data["site"] == chosen.site]
    rows = rows.set_index("record_id")
    return rows[chosen.columns], rows[TARGET].astype(int)


def build_feature_pipeline(variant: str = "main") -> Pipeline:
    """Unfitted preprocessing: impute, scale, one-hot encode and flag missing values."""
    chosen = get_variant(variant)
    transformers = [
        (
            "numeric",
            Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
            list(chosen.numeric),
        ),
        (
            "categorical",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    (
                        "encode",
                        OneHotEncoder(
                            categories=[CATEGORIES[name] for name in chosen.categorical],
                            drop="if_binary",
                            handle_unknown="error",
                            sparse_output=False,
                        ),
                    ),
                ]
            ),
            list(chosen.categorical),
        ),
    ]
    if chosen.missing_flags:
        # features="all" keeps the flag column even if the training rows have nothing missing.
        transformers.append(
            ("missing", MissingIndicator(features="all"), list(chosen.missing_flags))
        )
    columns = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("features", columns)]).set_output(transform="pandas")
