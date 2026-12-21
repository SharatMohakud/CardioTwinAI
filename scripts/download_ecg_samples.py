"""Download 10 sample ECGs (100 Hz) for the plots in notebooks/02_ecg_eda.ipynb.

Two human-validated training records per superclass, each with only that class.
The files are checked against the publisher's SHA-256 list. Needs the loaded database.

Run:  python scripts/download_ecg_samples.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from config import get_settings, setup_logging  # noqa: E402
from data_engineering.download import DownloadError, download_dataset  # noqa: E402
from data_engineering.ptbxl import SUPERCLASSES  # noqa: E402
from data_engineering.sources import ecg_sample_source  # noqa: E402
from database.queries import ecg_frame  # noqa: E402
from database.session import session_scope  # noqa: E402

RECORDS_PER_CLASS = 2


def main() -> int:
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.log_dir)
    try:
        with session_scope() as session:
            ecg = ecg_frame(session)
        candidates = ecg[ecg["validated_by_human"] & (ecg["strat_fold"] <= 8)]
        paths = []
        for name in SUPERCLASSES:
            only_this = candidates["superclasses"].map(lambda found, n=name: found == [n])
            paths += candidates.loc[only_this, "path_100hz"].head(RECORDS_PER_CLASS).tolist()
        download_dataset(ecg_sample_source(paths), settings.data_dir / "raw")
    except SQLAlchemyError as exc:
        logger.error("database error: %s", getattr(exc, "orig", None) or type(exc).__name__)
        return 1
    except DownloadError as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
