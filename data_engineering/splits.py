"""Fixed, leak-free train/validation/test splits for both datasets."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.2

# As recommended by the PTB-XL authors.
FOLD_TO_SPLIT = {**{fold: "train" for fold in range(1, 9)}, 9: "val", 10: "test"}

# Columns that do not describe the person; two rows equal in all others are duplicates.
_NOT_COMPARED = ["record_id", "is_duplicate"]


class LeakageError(ValueError):
    """The same person (or duplicate row) would be in more than one split."""


def check_no_leakage(split: pd.DataFrame, group_column: str) -> None:
    crossing = split.groupby(group_column)["split"].nunique()
    crossing = crossing[crossing > 1]
    if len(crossing):
        raise LeakageError(f"{len(crossing)} {group_column} value(s) are in more than one split")


def split_clinical(
    data: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> pd.DataFrame:
    """Train/test split of the UCI records, stratified by site and target.

    Exact duplicate rows form one group, and a group is always kept in one split.
    """
    split = data.sort_values("record_id", ignore_index=True)
    compared = [column for column in split.columns if column not in _NOT_COMPARED]
    split["duplicate_group"] = split.groupby(compared, dropna=False, sort=False).ngroup()

    # Duplicates agree on site and target, so one row can represent its whole group.
    groups = split.drop_duplicates("duplicate_group")
    strata = groups["site"] + "|" + groups["has_disease"].astype(str)
    _, test_groups = train_test_split(
        groups["duplicate_group"], test_size=test_size, random_state=seed, stratify=strata
    )
    in_test = split["duplicate_group"].isin(test_groups)
    split["split"] = in_test.map({True: "test", False: "train"})
    check_no_leakage(split, "duplicate_group")
    return split[["record_id", "site", "has_disease", "duplicate_group", "split"]]


def split_ecg(data: pd.DataFrame) -> pd.DataFrame:
    """PTB-XL split from its published folds, checked for patients in two splits."""
    split = data[["ecg_id", "patient_id", "strat_fold"]].copy()
    split["split"] = split["strat_fold"].map(FOLD_TO_SPLIT)
    if split["split"].isna().any():
        raise ValueError("strat_fold has values outside 1-10")
    check_no_leakage(split, "patient_id")
    return split
