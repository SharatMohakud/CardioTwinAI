"""Add (or remove) six labelled SYNTHETIC demo patients, DEMO-01 to DEMO-06, for learning the dashboard.

    python scripts/seed_demo_patients.py            # add them; running it again adds nothing twice
    python scripts/seed_demo_patients.py --list     # show the stories
    python scripts/seed_demo_patients.py --remove   # delete only these six and what was stored about them

They are invented people in the "App-entered SYNTHETIC test patients" dataset (is_synthetic = true).
UCI Heart Disease and PTB-XL rows are never touched, and no model is trained or evaluated on these
patients. Needs the database with all migrations (python -m alembic upgrade head).
The dashboard keeps answers for a minute: wait a minute, then press "R" on its page to see the change.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from api.demo_patients import DEMO_PATIENTS, remove, seed  # noqa: E402
from config import get_settings, setup_logging  # noqa: E402
from database.session import session_scope  # noqa: E402

logger = logging.getLogger("cardiotwin.demo")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--remove", action="store_true", help="delete the demo patients")
    group.add_argument("--list", action="store_true", help="print the demo patients and their stories")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    if args.list:
        for demo in DEMO_PATIENTS:
            print(f"{demo.patient_id} ({demo.sex}, {len(demo.visits)} visit(s)): {demo.story}")
        return 0
    try:
        with session_scope() as session:
            if args.remove:
                removed = remove(session)
                print(f"Removed {removed} demo patient(s). Nothing else was changed.")
                return 0
            added = seed(session)
    except (SQLAlchemyError, ValueError) as exc:
        logger.error("demo patients not changed: %s: %s", exc.__class__.__name__, str(exc).splitlines()[0])
        return 1
    for demo in DEMO_PATIENTS:
        print(f"{demo.patient_id}: {added[demo.patient_id]} visit(s) added, {len(demo.visits)} in total")
    print("All are SYNTHETIC (invented). In the dashboard choose the dataset 'App test patients'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
