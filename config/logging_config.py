"""Shared logging setup: console plus a rotating file in the logs folder."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> logging.Logger:
    """Configure the root logger once and return the project logger.

    Calling it again does not add duplicate handlers.
    """
    root = logging.getLogger()
    root.setLevel(level)

    if not any(getattr(h, "_cardiotwin", False) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(LOG_FORMAT))
        console._cardiotwin = True  # type: ignore[attr-defined]
        root.addHandler(console)

        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            file_handler = RotatingFileHandler(
                log_dir / "cardiotwin.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            )
            file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
            file_handler._cardiotwin = True  # type: ignore[attr-defined]
            root.addHandler(file_handler)

    return logging.getLogger("cardiotwin")
