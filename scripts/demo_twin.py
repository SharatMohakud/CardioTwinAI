"""Build a patient's twin, run a what-if scenario and save the run.

    python scripts/demo_twin.py --patient cleveland-0001 --set trestbps=130
    python scripts/demo_twin.py --patient cleveland-0001 --sweep systolic_bp=100:180:10 --plot sweep.png
    python scripts/demo_twin.py --patient 9898            # a PTB-XL patient: no risk prediction

Patient ids are the datasets' own ids (UCI: site-number, e.g. hungary-0042; PTB-XL: a number).
Needs the loaded database with migration 0002 (alembic upgrade head) and the trained risk model.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy.exc import SQLAlchemyError  # noqa: E402

from config import get_settings, setup_logging  # noqa: E402
from database.session import session_scope  # noqa: E402
from digital_twin.simulator import ScenarioError, SweepPoint, sensitivity, simulate  # noqa: E402
from digital_twin.state import Parameter, TwinError, build_twin  # noqa: E402
from digital_twin.storage import save_simulation  # noqa: E402
from models.cardiac_risk.predict import ModelNotTrainedError  # noqa: E402

logger = logging.getLogger("cardiotwin.twin")


def _pair(text: str) -> tuple[str, str]:
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected NAME=VALUE, got {text!r}")
    name, value = text.split("=", 1)
    return name.strip(), value.strip()


def _show(parameter: Parameter) -> str:
    if parameter.source == "unavailable":
        return "-"
    unit = f" {parameter.unit}" if parameter.unit and parameter.unit != "probability" else ""
    return f"{parameter.value}{unit}"


def print_comparison(result) -> None:
    baseline, scenario = result.baseline.parameters, result.scenario.parameters
    changed = {change.parameter for change in result.changes}
    rows = [
        (name, _show(before), before.source, _show(scenario[name]), scenario[name].source,
         "*" if name in changed else "")
        for name, before in baseline.items()
        if before.source != "unavailable" or scenario[name].source != "unavailable"
    ]
    header = ("parameter", "baseline", "source", "scenario", "source", "changed")
    widths = [max(len(str(row[i])) for row in [header, *rows]) for i in range(6)]
    for row in [header, *rows]:
        print("  ".join(str(cell).ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
    missing = [name for name, before in baseline.items()
               if before.source == "unavailable" and scenario[name].source == "unavailable"]
    print(f"\nUnavailable for this patient (no value, nothing invented): {', '.join(missing)}")


def print_sweep(name: str, points: list[SweepPoint]) -> None:
    print(f"\nSensitivity of the predicted risk to {name} (all else at baseline; source: simulated)")
    for point in points:
        print(f"  {point.value:g}: {point.probability:.4f}")


def plot_sweep(name: str, points: list[SweepPoint], baseline_value, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=(6, 4))
    ax.plot([p.value for p in points], [p.probability for p in points], marker="o")
    if baseline_value is not None:
        ax.axvline(baseline_value, color="grey", linestyle="--", label=f"measured baseline ({baseline_value})")
        ax.legend()
    ax.set(xlabel=name, ylabel="predicted risk (model output)",
           title="What-if sensitivity, one value changed at a time")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=110)
    plt.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patient", required=True, help="dataset's own patient id")
    parser.add_argument("--dataset", choices=["heart_disease", "ptbxl"], help="needed only if the id is in both")
    parser.add_argument("--set", type=_pair, action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("--sweep", type=_pair, metavar="NAME=START:STOP:STEP")
    parser.add_argument("--plot", type=Path, help="save the sweep as a PNG")
    parser.add_argument("--no-save", action="store_true", help="do not store the run in the database")
    parser.add_argument("--no-ecg", action="store_true", help="skip the ECG model (PTB-XL patients)")
    args = parser.parse_args()

    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)
    try:
        with session_scope() as session:
            twin = build_twin(session, args.patient, args.dataset, use_ecg_model=not args.no_ecg)
            result = simulate(twin, dict(args.set))
            print(f"Patient {twin.patient_id} ({twin.dataset_name}), latest record {twin.latest_record}, "
                  f"{len(twin.history)} stored record(s)\n")
            print_comparison(result)
            if result.baseline_risk and result.scenario_risk:
                print(f"\nPredicted risk: baseline {result.baseline_risk.probability:.4f}, "
                      f"scenario {result.scenario_risk.probability:.4f}, "
                      f"difference {result.risk_difference:+.4f}")
            else:
                print(f"\nNo risk prediction: {result.risk_unavailable_reason}")
            if result.not_used_by_risk_model:
                print(f"Not used by the risk model, so they cannot change the risk: {', '.join(result.not_used_by_risk_model)}")
            print("\nAssumptions:")
            for line in result.assumptions:
                print(f"  - {line}")
            print(f"\n{result.disclaimer}")

            if args.sweep:
                name, spec = args.sweep
                try:
                    start, stop, step = (float(part) for part in spec.split(":"))
                except ValueError:
                    raise ScenarioError("--sweep needs NAME=START:STOP:STEP, e.g. systolic_bp=100:180:10") from None
                if step <= 0 or stop < start:
                    raise ScenarioError("--sweep needs START <= STOP and a positive STEP")
                count = int(round((stop - start) / step)) + 1
                points = sensitivity(twin, name, [start + i * step for i in range(count)])
                print_sweep(name, points)
                if args.plot:
                    from digital_twin.simulator import canonical_name

                    plot_sweep(name, points, twin.value(canonical_name(name)), args.plot)
                    print(f"Plot saved to {args.plot}")

            if not args.no_save:
                run_id = save_simulation(session, result)
                print(f"\nSaved as simulation run {run_id}.")
    except (TwinError, ScenarioError, ModelNotTrainedError) as exc:
        logger.error("%s", exc)
        return 1
    except SQLAlchemyError as exc:
        logger.error("database error (is it running, and is migration 0002 applied?): %s", exc.__class__.__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
