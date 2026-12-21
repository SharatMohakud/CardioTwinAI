"""Phase 3 tests for the splits, database queries and ECG samples. All rows are synthetic."""
from __future__ import annotations

import hashlib

import pandas as pd
import pytest
from sqlalchemy import create_engine

from data_engineering import download, heart_disease, ptbxl
from data_engineering.sources import ecg_sample_source
from data_engineering.splits import LeakageError, split_clinical, split_ecg
from database.loaders import load_heart_disease, load_ptbxl
from database.models import Base
from database.queries import clinical_frame, ecg_frame
from database.session import session_scope
from tests.synthetic import clinical_table, write_heart_disease, write_ptbxl
from tests.test_data_engineering import FakeResponse, fake_web


@pytest.fixture
def data() -> pd.DataFrame:
    return clinical_table()


def test_every_record_is_in_exactly_one_split(data) -> None:
    split = split_clinical(data)
    assert sorted(split["record_id"]) == sorted(data["record_id"])
    assert split["record_id"].is_unique
    assert set(split["split"]) == {"train", "test"}
    assert (split["split"] == "test").mean() == pytest.approx(0.2, abs=0.02)


@pytest.mark.parametrize("seed", range(10))
def test_duplicates_stay_together_for_any_seed(data, seed) -> None:
    split = split_clinical(data, seed=seed)
    copies = split.groupby("duplicate_group").filter(lambda rows: len(rows) > 1)
    assert len(copies) == 4  # two pairs, one of them with missing values
    assert (copies.groupby("duplicate_group")["split"].nunique() == 1).all()


def test_split_is_reproducible_and_ignores_row_order(data) -> None:
    first = split_clinical(data)
    shuffled = data.sample(frac=1, random_state=1)
    pd.testing.assert_frame_equal(first, split_clinical(shuffled))
    assert not first["split"].equals(split_clinical(data, seed=7)["split"])


def test_split_is_stratified_by_site_and_target(data) -> None:
    split = split_clinical(data)
    shares = split.groupby(["site", "has_disease"])["split"].agg(lambda s: (s == "test").mean())
    assert shares.between(0.1, 0.3).all()


def ecg_table(folds: list[int], patients: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {"ecg_id": range(len(folds)), "patient_id": patients, "strat_fold": folds}
    )


def test_ecg_split_follows_the_folds() -> None:
    split = split_ecg(ecg_table(list(range(1, 11)), list(range(10))))
    assert split["split"].tolist() == ["train"] * 8 + ["val", "test"]


def test_ecg_split_rejects_patient_in_two_splits() -> None:
    with pytest.raises(LeakageError):
        split_ecg(ecg_table([1, 10], [5, 5]))


def test_ecg_split_rejects_unknown_fold() -> None:
    with pytest.raises(ValueError, match="outside 1-10"):
        split_ecg(ecg_table([1, 11], [5, 6]))


def test_queries_return_typed_tables(tmp_path) -> None:
    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    heart = heart_disease.build(write_heart_disease(tmp_path / "heart"))[0]
    ecg = ptbxl.build(write_ptbxl(tmp_path / "ecg"))[0]
    with session_scope(engine) as session:
        load_heart_disease(session, heart, is_synthetic=True)
        load_ptbxl(session, ecg, is_synthetic=True)
    with session_scope(engine) as session:
        clinical, records = clinical_frame(session), ecg_frame(session)

    assert clinical["record_id"].is_monotonic_increasing and len(clinical) == 6
    row = clinical.set_index("record_id").loc["switzerland-0001"]
    assert (row["sex"], row["exercise_angina"], row["st_depression"]) == ("male", 1.0, -0.5)
    assert pd.isna(row["cholesterol"])
    assert clinical["exercise_angina"].dtype == clinical["thal"].dtype == "float64"
    assert records["ecg_id"].tolist() == [1, 2, 3]
    assert records["patient_id"].tolist() == [100, 100, 200]
    assert records["superclasses"].tolist() == [["NORM"], [], ["MI", "HYP"]]


def test_ecg_samples_are_checked_and_saved_in_subfolders(tmp_path, monkeypatch) -> None:
    path = "records100/00000/00001_lr"
    source = ecg_sample_source([path])
    sums = "".join(f"{hashlib.sha256(b'x').hexdigest()} {path}.{end}\n" for end in ("hea", "dat"))
    pages = {remote.url: FakeResponse(b"x") for remote in source.files}
    pages[source.files[0].url] = FakeResponse(sums.encode())
    fake_web(monkeypatch, pages)
    folder = download.download_dataset(source, tmp_path)
    assert (folder / f"{path}.dat").read_bytes() == b"x"


def test_ecg_sample_count_is_limited() -> None:
    with pytest.raises(ValueError, match="at most 20"):
        ecg_sample_source([f"r{i}" for i in range(21)])
