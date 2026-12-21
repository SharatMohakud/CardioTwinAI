"""SYNTHETIC inputs in the same format as the real files. No real patient data."""
from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_engineering.heart_disease import ARCHIVE_NAME, SITE_FILES

HEART_ROWS = {
    # The second row repeats the first; the third has missing vessels.
    "cleveland": (
        "50.0,1.0,1.0,140.0,230.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
        "50.0,1.0,1.0,140.0,230.0,1.0,2.0,150.0,0.0,2.3,3.0,0.0,6.0,0\n"
        "61.0,0.0,4.0,130.0,250.0,0.0,0.0,110.0,1.0,1.5,2.0,?,3.0,2\n"
    ),
    "hungary": "40,1,2,120,-9,0,0,170,0,0,?,?,?,0\n",
    # Cholesterol 0 means missing.
    "switzerland": "55,1,4,115,0,?,0,120,1,-0.5,2,?,7,3\n",
    # Blood pressure 0 means missing.
    "va_long_beach": "66,1,3,0,210,1,1,?,?,?,?,?,?,1\n",
}


def write_heart_disease(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / ARCHIVE_NAME, "w") as archive:
        for site, text in HEART_ROWS.items():
            archive.writestr(SITE_FILES[site], text)
    return folder


def write_ptbxl(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "ecg_id": [1, 2, 3],
            "patient_id": [100.0, 100.0, 200.0],
            "age": [56.0, 57.0, 300.0],
            "sex": [1, 1, 0],
            "height": [None, 165.0, None],
            "weight": [63.0, None, None],
            "recording_date": ["1990-01-01 09:00:00", "1991-01-01 09:00:00", "1992-02-02 10:30:00"],
            "report": ["synthetic normal", None, "synthetic infarction"],
            "scp_codes": ["{'NORM': 100.0, 'SR': 0.0}", "{'SR': 0.0}", "{'IMI': 0.0, 'LVH': 50.0}"],
            "validated_by_human": [True, False, True],
            "strat_fold": [3, 3, 10],
            "filename_lr": [f"records100/00000/0000{i}_lr" for i in (1, 2, 3)],
            "filename_hr": [f"records500/00000/0000{i}_hr" for i in (1, 2, 3)],
        }
    ).to_csv(folder / "ptbxl_database.csv", index=False)
    pd.DataFrame(
        {"diagnostic": [1.0, 1.0, 1.0, None], "diagnostic_class": ["NORM", "MI", "HYP", None]},
        index=["NORM", "IMI", "LVH", "SR"],
    ).to_csv(folder / "scp_statements.csv")
    return folder


def clinical_table(rows_per_site: int = 60) -> pd.DataFrame:
    """Random rows shaped like `clinical_frame`, with the real sites' missing-value pattern."""
    rng = np.random.default_rng(0)
    frames = []
    for site in SITE_FILES:
        n = rows_per_site
        frame = pd.DataFrame(
            {
                "record_id": [f"{site}-{i:04d}" for i in range(1, n + 1)],
                "sex": rng.choice(["male", "female"], n),
                "site": site,
                "age": rng.integers(30, 78, n).astype(float),
                "chest_pain_type": rng.integers(1, 5, n).astype(float),
                "resting_bp": rng.integers(90, 200, n).astype(float),
                "cholesterol": rng.integers(120, 400, n).astype(float),
                "fasting_blood_sugar_high": rng.integers(0, 2, n).astype(float),
                "resting_ecg": rng.integers(0, 3, n).astype(float),
                "max_heart_rate": rng.integers(70, 200, n).astype(float),
                "exercise_angina": rng.integers(0, 2, n).astype(float),
                "st_depression": rng.integers(0, 50, n) / 10,
                "st_slope": rng.integers(1, 4, n).astype(float),
                "major_vessels": rng.integers(0, 4, n).astype(float),
                "thal": rng.choice([3.0, 6.0, 7.0], n),
                "diagnosis_num": (np.arange(n) % 2).astype(float),
                "is_duplicate": False,
            }
        )
        if site != "cleveland":
            frame[["st_slope", "major_vessels", "thal"]] = np.nan
            frame.loc[::7, "resting_bp"] = np.nan
        if site == "switzerland":
            frame["cholesterol"] = np.nan
        if site in ("cleveland", "hungary"):  # one exact repeat, with a different record id
            repeat = frame.iloc[[7]].assign(record_id=f"{site}-9999", is_duplicate=True)
            frame = pd.concat([frame, repeat])
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data["has_disease"] = data["diagnosis_num"] > 0
    return data
