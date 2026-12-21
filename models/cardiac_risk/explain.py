"""How much each measurement moved a prediction.

Contributions are in the model's own unit (log-odds, or probability for the random forest),
relative to an average training record. They describe the model, not medical causes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def source_feature(output_column: str, features: list[str]) -> str:
    """Original measurement behind a pipeline output column, e.g. sex_male -> sex."""
    name = output_column.removeprefix("missingindicator_")
    matches = [feature for feature in features if name == feature or name.startswith(f"{feature}_")]
    if not matches:
        raise ValueError(f"no source feature for column {output_column!r}")
    return max(matches, key=len)


def column_contributions(
    pipeline: Pipeline, rows: pd.DataFrame, background: pd.Series
) -> pd.DataFrame:
    """One contribution per row and pipeline output column.

    `background` holds the mean of each output column over the training rows.
    """
    model = pipeline.named_steps["model"]
    transformed = pipeline.named_steps["preprocess"].transform(rows).astype(float)
    if isinstance(model, LogisticRegression):
        return (transformed - background[transformed.columns]) * model.coef_[0]

    import shap  # imported here because it is slow and only needed for tree models

    values = np.asarray(shap.TreeExplainer(model).shap_values(transformed))
    if values.ndim == 3:  # random forest: one set per class, keep "has disease"
        values = values[:, :, 1]
    return pd.DataFrame(values, index=transformed.index, columns=transformed.columns)


def feature_contributions(
    pipeline: Pipeline, rows: pd.DataFrame, background: pd.Series
) -> pd.DataFrame:
    """Contributions summed to one column per original measurement."""
    columns = column_contributions(pipeline, rows, background)
    names = {column: source_feature(column, list(rows.columns)) for column in columns}
    return columns.T.groupby(names).sum().T
