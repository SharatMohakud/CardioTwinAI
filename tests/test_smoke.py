"""Phase 1 smoke tests: the skeleton imports, settings load, logging works."""
from __future__ import annotations

import importlib
import logging
from pathlib import Path

import pytest

from config.settings import PROJECT_ROOT, Settings, get_settings
from config.logging_config import setup_logging

PACKAGES = [
    "config",
    "agents",
    "agents.routing_agent",
    "agents.risk_agent",
    "agents.ecg_agent",
    "agents.digital_twin_agent",
    "agents.monitoring_agent",
    "agents.response_aggregator",
    "data_engineering",
    "digital_twin",
    "api",
    "dashboard",
    "database",
    "models.cardiac_risk",
    "models.ecg",
]

REQUIRED_FILES = [
    "README.md",
    "CLAUDE.md",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "docs/ARCHITECTURE.md",
    "docs/PROGRESS_LOG.md",
]


@pytest.mark.parametrize("package", PACKAGES)
def test_package_imports(package: str) -> None:
    assert importlib.import_module(package) is not None


@pytest.mark.parametrize("relative_path", REQUIRED_FILES)
def test_required_files_exist(relative_path: str) -> None:
    assert (PROJECT_ROOT / relative_path).is_file(), f"missing {relative_path}"


def test_data_folders_exist() -> None:
    for folder in ("data/raw", "data/processed", "data/external"):
        assert (PROJECT_ROOT / folder).is_dir()


def test_core_dependencies_import() -> None:
    for name in ("numpy", "pandas", "scipy", "pydantic", "pydantic_settings"):
        importlib.import_module(name)


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    settings = Settings(_env_file=None)
    assert settings.app_name == "CardioTwin AI"
    assert settings.llm_provider == "none"
    assert settings.data_dir == PROJECT_ROOT / "data"


def test_settings_read_env_example() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert settings.api_port == 8000
    assert settings.database_url.startswith("postgresql")


def test_settings_reject_bad_log_level() -> None:
    with pytest.raises(ValueError):
        Settings(_env_file=None, log_level="LOUD")


def test_get_settings_is_cached() -> None:
    assert get_settings() is get_settings()


def test_logging_setup_no_duplicate_handlers(tmp_path: Path) -> None:
    setup_logging("INFO", tmp_path)
    count = len(logging.getLogger().handlers)
    logger = setup_logging("INFO", tmp_path)
    assert len(logging.getLogger().handlers) == count
    logger.info("smoke test log line")


def test_env_file_is_gitignored() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore.splitlines()
    assert ".venv/" in gitignore
