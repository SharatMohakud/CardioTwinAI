"""Download all PTB-XL 100 Hz waveforms (about 0.5 GB, 43,598 small files).

Every file is checked against the publisher's SHA-256 list. Run it again to continue
after an interruption. The 500 Hz files are not downloaded.

Run:  python scripts/download_ecg_100hz.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings, setup_logging  # noqa: E402
from data_engineering.download import DownloadError, download_many, read_checksums  # noqa: E402
from data_engineering.sources import PTBXL, PTBXL_MIRROR  # noqa: E402


def main() -> int:
    settings = get_settings()
    logger = setup_logging(settings.log_level, settings.log_dir)
    folder = settings.data_dir / "raw" / PTBXL.key
    try:
        checksums = {
            name: checksum
            for name, checksum in read_checksums(folder / PTBXL.checksum_file).items()
            if name.startswith("records100/")
        }
        counts = download_many(PTBXL_MIRROR, checksums, folder, workers=32)
    except FileNotFoundError as exc:
        logger.error("%s. Run scripts/download_data.py ptbxl first.", exc)
        return 1
    except DownloadError as exc:
        logger.error("%s", exc)
        return 1
    logger.info("100 Hz waveforms complete and verified: %s", counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
