"""Ask the agents a question and print the answer and the agent trace.

    python scripts/ask.py "Analyze the cardiac risk of patient cleveland-0001"
    python scripts/ask.py "Analyze this patient's ECG" --patient 9898
    python scripts/ask.py "Show the health trends for cleveland-0001" --json

Rule-based routing; no LLM and no API key. Needs the loaded database (alembic upgrade head)
and the trained models. Every question is logged in agent_execution_logs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import get_settings, setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--patient", help="patient for questions like 'this patient' (e.g. cleveland-0001, 9898)")
    parser.add_argument("--dataset", choices=["heart_disease", "ptbxl"])
    parser.add_argument("--json", action="store_true", help="print the full structured response")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    from agents.routing_agent.graph import run_query

    response = run_query(args.question, args.patient, args.dataset)
    if args.json:
        print(json.dumps(response, indent=2, default=str))
        return 0
    print(response["answer"])
    print(f"\nTrace (run {response['run_id']}, status {response['status']}, {response['duration_ms']} ms, "
          f"classifier: {response['classifier']}):")
    for step in response["trace"]:
        detail = f"  {step['detail']}" if step.get("detail") else ""
        print(f"  {step['step']:<20} {step['status']:<15} {step['ms']:>8} ms{detail}")
    return 0 if response["status"] in ("ok", "fallback", "partial") else 1


if __name__ == "__main__":
    sys.exit(main())
