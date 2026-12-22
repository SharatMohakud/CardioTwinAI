"""Run the monitoring rules on every stored patient and count the events (nothing is saved).

    python scripts/scan_monitoring.py
    python scripts/scan_monitoring.py --json docs/monitoring_scan.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from data_engineering.sources import PTBXL  # noqa: E402
from database.models import Dataset, Patient  # noqa: E402
from database.session import session_scope  # noqa: E402


def _scan(chunk: list[tuple[str, str]], now: datetime) -> dict[str, Counter]:
    from agents.monitoring_agent.agent import _ecg_cache, monitor_twin
    from digital_twin.state import build_twin

    counts: dict[str, Counter] = {}
    cache = _ecg_cache()
    with session_scope() as session:
        for dataset, patient in chunk:
            twin = build_twin(session, patient, dataset, use_ecg_model=False, with_risk=False)
            found = counts.setdefault(dataset, Counter())
            found["patients"] += 1
            events = monitor_twin(twin, now, cache if dataset == PTBXL.key else None)
            for event in events:
                found[f"{event.event_type} / {event.severity}"] += 1
                if event.event_type in ("threshold", "trend", "change_from_baseline"):
                    found[f"{event.event_type} / {event.severity} / {event.parameter}"
                          + (f" / {event.value}" if event.event_type == "trend" else "")
                          + (f" / {event.threshold}" if event.event_type == "threshold" else "")] += 1
            if any(e.event_type == "threshold" and e.severity in ("warning", "critical") for e in events):
                found["patients with a warning or critical threshold flag"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    with session_scope() as session:
        patients = session.execute(select(Dataset.key, Patient.external_id).join(Patient)).all()
    patients = [tuple(row) for row in patients]
    now = datetime.now(UTC)
    chunks = [patients[i::args.workers] for i in range(args.workers)]
    totals: dict[str, Counter] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(_scan, chunks, [now] * len(chunks)):
            for dataset, counts in result.items():
                totals.setdefault(dataset, Counter()).update(counts)
    report = {dataset: dict(sorted(counts.items())) for dataset, counts in sorted(totals.items())}
    print(json.dumps(report, indent=2))
    print(f"{len(patients)} patients in {time.perf_counter() - started:.0f} s")
    if args.json:
        args.json.write_text(json.dumps({"scanned_at": now.isoformat(), "counts": report}, indent=2) + "\n",
                             encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
