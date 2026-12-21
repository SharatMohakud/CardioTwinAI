"""Clean and validate the raw datasets, save them to data/processed, optionally load the database.

Run:  python scripts/build_data.py                      (files only)
      python scripts/build_data.py --load-db            (also load PostgreSQL)
      python scripts/build_data.py --load-db --replace  (reload datasets already there)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from config import get_settings, setup_logging  # noqa: E402
from data_engineering import heart_disease, ptbxl  # noqa: E402
from data_engineering.quality import DataQualityError  # noqa: E402
from database.loaders import (  # noqa: E402
    DatasetAlreadyLoadedError,
    load_heart_disease,
    load_ptbxl,
)
from database.session import session_scope  # noqa: E402

PIPELINES = {
    "heart_disease": (heart_disease.build, load_heart_disease),
    "ptbxl": (ptbxl.build, load_ptbxl),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--load-db", action="store_true", help="load into DATABASE_URL")
    parser.add_argument("--replace", action="store_true", help="reload existing datasets")
    args = parser.parse_args()

    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.log_dir)
    processed = settings.data_dir / "processed"
    try:
        for key, (build, load) in PIPELINES.items():
            data, report = build(settings.data_dir / "raw" / key)
            report.save(processed / f"{key}_quality.json")
            for warning in report.warnings:
                logger.warning("%s: %s", key, warning)
            report.raise_on_errors()

            output = data.copy()
            for column in ("scp_codes", "superclasses"):
                if column in output:
                    output[column] = output[column].map(json.dumps)
            output.to_csv(processed / f"{key}.csv", index=False, encoding="utf-8")
            logger.info("%s: %d rows saved, details %s", key, len(data), report.details)

            if args.load_db:
                with session_scope() as session:
                    count = load(session, data, replace=args.replace)
                logger.info("%s: %d records loaded into the database", key, count)
    except FileNotFoundError as exc:
        logger.error("%s. Run scripts/download_data.py first.", exc)
        return 1
    except (DataQualityError, DatasetAlreadyLoadedError) as exc:
        logger.error("%s", exc)
        return 1
    except SQLAlchemyError as exc:
        # Only the driver's message: the full text can contain a whole batch of rows.
        logger.error("database error: %s", getattr(exc, "orig", None) or type(exc).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
