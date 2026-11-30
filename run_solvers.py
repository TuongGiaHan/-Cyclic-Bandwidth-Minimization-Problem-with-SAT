
"""
Usage:
    python experiments/run_solvers.py --solver cplex_cp --all
    python experiments/run_solvers.py --solver cplex_mip --all
    python experiments/run_solvers.py --solver gurobi --all
    python experiments/run_solvers.py --solver cp_sat --all
    python experiments/run_solvers.py --solver all --all

Resume:
    python experiments/run_solvers.py --solver all --all --resume

Run selected instances:
    python experiments/run_solvers.py --solver all --names path20 cycle20
"""

import argparse
import csv
import json
import sys
import time
import math
import importlib
import traceback
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.graph import list_instances, read_rnd

SOLVERS = {
    "cplex_cp": {
        "label": "CPLEX_CP",
        "module": "solvers.cplex_cp_solver",
        "function_candidates": ["solve_cbmp_cp"],
        "output": "experiments/results/cplex_cp.csv",
    },
    "cplex_mip": {
        "label": "CPLEX_MIP",
        "module": "solvers.cplex_mip_solver",
        "function_candidates": [
            "solve_cbmp_mip",
            "solve_cbmp_cplex_mip",
            "solve_cbmp_cplex",
        ],
        "output": "experiments/results/cplex_mip.csv",
    },
    "gurobi": {
        "label": "GUROBI",
        "module": "solvers.gurobi_solver",
        "function_candidates": ["solve_cbmp_gurobi"],
        "output": "experiments/results/gurobi.csv",
    },
    "cp_sat": {
        "label": "CP_SAT",
        "module": "solvers.cp_sat_solver",
        "function_candidates": [
            "solve_cbmp_cp_sat",
            "solve_cbmp_cpsat",
            "solve_cbmp_ortools",
        ],
        "output": "experiments/results/cp_sat.csv",
    },
}


FIELDS = ["run_id", "started_at", "instance", "n", "m", "solver", "symmetry",
    "timeout", "status", "solver_status", "best", "verified_bandwidth",
    "best_bound", "lb_proven", "seconds", "positions", "note"]


FINISHED_STATUSES = {"OPT", "FEAS", "TIMEOUT", "NOSOL", "ERR"}

def verify_positions(n, edges, positions):
    if positions is None:
        return False, None, "No position assignment returned"

    if len(positions) != n:
        return False, None, f"Expected {n} positions, got {len(positions)}"

    if any(p is None for p in positions):
        return False, None, "Position assignment contains None values"

    if sorted(positions) != list(range(n)):
        return False, None, "Positions are not a permutation"

    bandwidth = 0

    for u, v in edges:
        delta = abs(positions[u] - positions[v])
        distance = min(delta, n - delta)
        bandwidth = max(bandwidth, distance)

    return True, bandwidth, "Verified"


def load_solver(solver_key):
    """
    Import a solver module and locate its solve function.
    """

    config = SOLVERS[solver_key]

    module = importlib.import_module(config["module"])

    for function_name in config["function_candidates"]:
        solve_function = getattr(module, function_name, None)

        if callable(solve_function):
            return solve_function

    raise ImportError(
        f"Cannot find solver function in {config['module']}. "
        f"Tried: {config['function_candidates']}"
    )


def normalize_status(raw_status, has_solution, optimal):
    """
    Normalize solver statuses into common benchmark labels.
    """

    text = str(raw_status).lower()

    if has_solution and optimal:
        return "OPT"

    if has_solution:
        return "FEAS"

    if any(word in text for word in (
        "time limit",
        "timeout",
        "timelimit",
        "unknown",
        "interrupted",
    )):
        return "TIMEOUT"

    if any(word in text for word in (
        "infeasible",
        "no solution",
        "no_solution",
    )):
        return "NOSOL"

    return "NOSOL"


def is_optimal(raw_status, result):
    """
    Determine whether the solver proved optimality.
    """

    if result.get("optimal") is True:
        return True

    text = str(raw_status).lower()

    return (
        "optimal" in text
        and "not optimal" not in text
    )


def read_existing_csv(path):
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != FIELDS:
            raise ValueError(
                f"CSV header mismatch: {path}"
            )

        return list(reader)


def get_completed(rows, solver_label, symmetry, timeout):
    completed = set()

    for row in rows:
        try:
            same_config = (
                row["solver"] == solver_label
                and row["symmetry"] == str(symmetry)
                and float(row["timeout"]) == float(timeout)
            )
        except (ValueError, TypeError, KeyError):
            same_config = False

        if (
            same_config
            and row.get("status") in FINISHED_STATUSES
        ):
            completed.add(row.get("instance"))

    return completed


def write_row(writer, file_handle, row):
    writer.writerow(row)
    file_handle.flush()


def benchmark_instance(solver_key, solve_function, instance_name,
    instance_path, timeout, symmetry, run_id, started_at):
    graph = read_rnd(instance_path)

    start = time.perf_counter()

    result = solve_function(
        n=graph.n,
        edges=graph.edges,
        time_limit=timeout,
        symmetry_breaking=symmetry,
    )

    elapsed = time.perf_counter() - start

    positions = result.get("positions")
    objective = result.get("objective")
    raw_status = result.get("status", "UNKNOWN")

    has_solution = positions is not None
    optimal = is_optimal(raw_status, result)

    status = normalize_status(
        raw_status,
        has_solution,
        optimal,
    )

    valid, verified, verification_note = verify_positions(
        graph.n,
        graph.edges,
        positions,
    )

    # Invalid solver solution
    if has_solution and not valid:
        status = "ERR"
        verification_note = "INVALID SOLUTION: " + verification_note

    # Objective consistency check
    if (
        valid
        and objective is not None
        and verified != objective
    ):
        status = "ERR"
        verification_note = (
            f"Objective mismatch: solver={objective}, "
            f"verified={verified}"
        )

    # No solution returned
    if not has_solution:
        valid = False
        verified = None
        objective = None

    # Proven optimality
    lb_proven = status == "OPT"

    # Best bound may not be available in every solver.
    best_bound = None

    if best_bound is not None:
        try:
            best_bound = round(float(best_bound), 6)
        except (TypeError, ValueError):
            best_bound = None

    row = {
        "run_id": run_id,
        "started_at": started_at,
        "instance": instance_name,
        "n": graph.n,
        "m": graph.m,
        "solver": SOLVERS[solver_key]["label"],
        "symmetry": symmetry,
        "timeout": timeout,
        "status": status,
        "solver_status": str(raw_status),
        "best": objective if valid else None,
        "verified_bandwidth": verified if valid else None,
        "best_bound": best_bound,
        "lb_proven": lb_proven,
        "seconds": round(elapsed, 6),
        "positions": (
            json.dumps(positions)
            if valid else None
        ),
        "note": verification_note,
    }

    return row


def run_solver(solver_key, names, found, timeout, symmetry, resume):
    config = SOLVERS[solver_key]
    solver_label = config["label"]
    out_path = ROOT / config["output"]

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load solver function
    print(f"\n{'=' * 70}")
    print(f"Solver: {solver_label}")
    print(f"{'=' * 70}")

    try:
        solve_function = load_solver(solver_key)
    except Exception as exc:
        traceback.print_exc()
        print(
            f"ERROR loading {solver_label}: "
            f"{type(exc).__name__}: {exc}"
        )
        return

    # Resume handling
    if resume:
        if not out_path.exists():
            print(f"Cannot resume: CSV not found: {out_path}")
            return

        try:
            existing_rows = read_existing_csv(out_path)
        except Exception as exc:
            traceback.print_exc()
            print(f"Cannot read CSV: {exc}")
            return

        completed = get_completed(
            existing_rows,
            solver_label,
            symmetry,
            timeout,
        )
    else:
        completed = set()
        if out_path.exists():
            out_path.unlink()

    new_file = (
        not out_path.exists()
        or out_path.stat().st_size == 0
    )

    now = datetime.now().astimezone()
    run_id = now.strftime("%Y%m%dT%H%M%S%z")
    started_at = now.isoformat(timespec="seconds")

    total = len(names)
    run_count = 0

    with out_path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=FIELDS,
            lineterminator="\n",
        )

        if new_file:
            writer.writeheader()
            csv_file.flush()

        for index, name in enumerate(names, start=1):

            if name in completed:
                print(
                    f"[{index:3d}/{total}] "
                    f"{name:20s} SKIP (already completed)",
                    flush=True,
                )
                continue

            print(
                f"\n[{index:3d}/{total}] Running {name}...",
                flush=True,
            )

            try:
                row = benchmark_instance(
                    solver_key=solver_key,
                    solve_function=solve_function,
                    instance_name=name,
                    instance_path=found[name],
                    timeout=timeout,
                    symmetry=symmetry,
                    run_id=run_id,
                    started_at=started_at,
                )

            except Exception as exc:
                traceback.print_exc()
                row = {
                    "run_id": run_id,
                    "started_at": started_at,
                    "instance": name,
                    "n": None,
                    "m": None,
                    "solver": solver_label,
                    "symmetry": symmetry,
                    "timeout": timeout,
                    "status": "ERR",
                    "solver_status": None,
                    "best": None,
                    "verified_bandwidth": None,
                    "best_bound": None,
                    "lb_proven": False,
                    "seconds": None,
                    "positions": None,
                    "note": f"{type(exc).__name__}: {exc}",
                }

            write_row(writer, csv_file, row)
            run_count += 1

            print(
                f"{name:20s} "
                f"status={row['status']:8s} "
                f"best={row['best']} "
                f"verified={row['verified_bandwidth']} "
                f"time={row['seconds']}s "
                f"note={row['note']}",
                flush=True,
            )

    print(f"\nFinished solver: {solver_label}")
    print(f"Results: {out_path}")
    print(f"New instances processed: {run_count}")

def main():
    ap = argparse.ArgumentParser(
        description="Unified CBMP benchmark runner for 4 solvers"
    )

    ap.add_argument(
        "--dir",
        default="instances",
        help="Instance directory",
    )

    ap.add_argument(
        "--solver",
        choices=[
            "cplex_cp",
            "cplex_mip",
            "gurobi",
            "cp_sat",
            "all",
        ],
        required=True,
        help="Solver to run",
    )

    ap.add_argument(
        "--all",
        action="store_true",
        help="Run all instances",
    )

    ap.add_argument(
        "--names",
        nargs="*",
        default=[],
        help="Specific instance names",
    )

    ap.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="Time limit per instance in seconds",
    )

    ap.add_argument(
        "--no-sym",
        action="store_true",
        help="Disable symmetry breaking",
    )

    ap.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing CSV results",
    )

    args = ap.parse_args()

    if not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("--timeout must be a positive number")

    if args.all and args.names:
        ap.error("Use either --all or --names, not both")

    if not args.all and not args.names:
        ap.error("You must specify --all or --names")

    if args.names and len(args.names) != len(set(args.names)):
        ap.error("Duplicate instance names")

    instance_dir = Path(args.dir)

    if not instance_dir.is_dir():
        ap.error(f"Instance directory not found: {instance_dir}")

    found = dict(list_instances(instance_dir))

    names = sorted(found) if args.all else args.names

    missing = [
        name for name in names
        if name not in found
    ]

    if missing:
        ap.error(
            f"Instances not found: {missing}. "
            f"Available instances: {len(found)}"
        )

    print(f"Instances found: {len(found)}")
    print(f"Instances selected: {len(names)}")

    symmetry = not args.no_sym

    if args.solver == "all":
        solver_keys = [ "cplex_cp", "cplex_mip", "gurobi", "cp_sat"]
    else:
        solver_keys = [args.solver]

    for solver_key in solver_keys:
        run_solver(
            solver_key=solver_key,
            names=names,
            found=found,
            timeout=args.timeout,
            symmetry=symmetry,
            resume=args.resume,
        )

    print("\n" + "=" * 70)
    print("ALL BENCHMARKS FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
