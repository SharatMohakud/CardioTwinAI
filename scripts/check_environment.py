"""Print the Python version and whether each dependency is installed.

Run:  python scripts/check_environment.py
Exit code 0 = every required package is present.
"""
from __future__ import annotations

import importlib
import platform
import sys

REQUIRED = ["numpy", "pandas", "scipy", "pydantic", "pydantic_settings", "dotenv", "pytest",
            "sqlalchemy", "alembic", "psycopg", "wfdb", "requests"]
RECOMMENDED_PYTHON = ((3, 11), (3, 12))


def main() -> int:
    print(f"Python      : {sys.version.split()[0]} ({platform.architecture()[0]})")
    print(f"Executable  : {sys.executable}")
    print(f"Platform    : {platform.platform()}")
    in_venv = sys.prefix != sys.base_prefix
    print(f"In venv     : {in_venv}")

    if sys.version_info[:2] not in RECOMMENDED_PYTHON:
        print("WARNING     : Python 3.11 or 3.12 is recommended (PyTorch/XGBoost wheels).")

    missing = []
    for name in REQUIRED:
        try:
            module = importlib.import_module(name)
            print(f"  OK  {name:<18} {getattr(module, '__version__', '')}")
        except ImportError:
            print(f"  MISSING {name}")
            missing.append(name)

    if missing:
        print(f"\nMissing packages: {missing}. Run: pip install -r requirements.txt")
        return 1
    print("\nEnvironment ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
