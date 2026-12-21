"""Download the public datasets into data/raw.

Run:  python scripts/download_data.py [heart_disease] [ptbxl] [--force]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings, setup_logging  # noqa: E402
from data_engineering.download import DownloadError, download_dataset  # noqa: E402
from data_engineering.sources import DATASETS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", help=f"any of {sorted(DATASETS)}; default: all")
    parser.add_argument("--force", action="store_true", help="download again")
    args = parser.parse_args()
    unknown = set(args.datasets) - set(DATASETS)
    if unknown:
        parser.error(f"unknown dataset(s): {sorted(unknown)}")

    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.log_dir)
    for key in args.datasets or DATASETS:
        try:
            download_dataset(DATASETS[key], settings.data_dir / "raw", force=args.force)
        except DownloadError as exc:
            logger.error("%s", exc)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
