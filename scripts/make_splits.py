"""Create the fixed train/test splits from the database.

Writes the record ids to data/processed/splits (git-ignored) and a summary to docs/SPLITS.md.

Run:  python scripts/make_splits.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from config import get_settings, setup_logging  # noqa: E402
from config.settings import PROJECT_ROOT  # noqa: E402
from data_engineering.download import sha256_of  # noqa: E402
from data_engineering.ptbxl import SUPERCLASSES  # noqa: E402
from data_engineering.splits import SEED, TEST_SIZE, split_clinical, split_ecg  # noqa: E402
from database.queries import clinical_frame, ecg_frame  # noqa: E402
from database.session import session_scope  # noqa: E402


def markdown_table(header: list[str], rows: list[list[object]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def share(part: int, whole: int) -> str:
    return f"{part:,} ({part / whole:.1%})"


def clinical_summary(split: pd.DataFrame) -> str:
    rows = []
    for site in ["all", *sorted(split["site"].unique())]:
        part = split if site == "all" else split[split["site"] == site]
        for name in ("train", "test"):
            chosen = part[part["split"] == name]
            rows.append(
                [site, name, len(chosen), share(int(chosen["has_disease"].sum()), len(chosen))]
            )
    return markdown_table(["Site", "Split", "Records", "With heart disease"], rows)


def ecg_summary(split: pd.DataFrame, ecg: pd.DataFrame) -> str:
    merged = split.merge(ecg[["ecg_id", "superclasses"]], on="ecg_id", validate="one_to_one")
    rows = []
    for name in ("train", "val", "test"):
        chosen = merged[merged["split"] == name]
        counts = [
            share(int(chosen["superclasses"].map(lambda found, s=s: s in found).sum()), len(chosen))
            for s in SUPERCLASSES
        ]
        none = share(int((chosen["superclasses"].map(len) == 0).sum()), len(chosen))
        rows.append(
            [name, f"{len(chosen):,}", f"{chosen['patient_id'].nunique():,}", *counts, none]
        )
    return markdown_table(["Split", "Records", "Patients", *SUPERCLASSES, "No class"], rows)


def main() -> int:
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.log_dir)
    try:
        with session_scope() as session:
            clinical, ecg = clinical_frame(session), ecg_frame(session)
    except SQLAlchemyError as exc:
        logger.error("database error: %s", getattr(exc, "orig", None) or type(exc).__name__)
        return 1
    if clinical.empty or ecg.empty:
        logger.error("The database has no data. Run scripts/build_data.py --load-db first.")
        return 1

    clinical_split, ecg_split = split_clinical(clinical), split_ecg(ecg)
    folder = settings.data_dir / "processed" / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    hashes = []
    for name, split in (("heart_disease", clinical_split), ("ptbxl", ecg_split)):
        path = folder / f"{name}_split.csv"
        split.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        hashes.append([path.name, f"`{sha256_of(path)}`"])
        logger.info("%s: %s", path.name, split["split"].value_counts().to_dict())

    repeated = clinical_split[clinical_split.duplicated("duplicate_group", keep=False)]
    duplicates = [
        [", ".join(group["record_id"]), group["split"].iloc[0]]
        for _, group in repeated.groupby("duplicate_group")
    ]
    text = f"""# Data splits

Written by `python scripts/make_splits.py`; do not edit by hand. The record ids are in
`data/processed/splits/` (not committed). The same data gives the same files, so the SHA-256
values below show whether a split has changed.

{markdown_table(["File", "SHA-256"], hashes)}

## UCI Heart Disease

{1 - TEST_SIZE:.0%} train, {TEST_SIZE:.0%} test, seed {SEED}, stratified by site and target.
The Cleveland-only variant uses the Cleveland rows of this same split.
There is no separate validation set: Phase 4 should tune with cross-validation on the training rows.

{clinical_summary(clinical_split)}

Exact duplicates are kept together:

{markdown_table(["Records", "Split"], duplicates)}

## PTB-XL

Folds 1-8 train, 9 validation, 10 test. No patient is in more than one split.
A record can have several classes, so a row can add up to more than 100%.

{ecg_summary(ecg_split, ecg)}
"""
    (PROJECT_ROOT / "docs" / "SPLITS.md").write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
