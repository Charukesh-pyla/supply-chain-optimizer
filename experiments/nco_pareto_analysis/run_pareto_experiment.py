#!/usr/bin/env python
"""Run the isolated Pareto-frontier experiment.

This driver:
  1. solves one LP baseline per demand scenario,
  2. verifies the analytical variance-gradient with finite differences,
  3. solves 12 variance-penalized NCO configurations per scenario, warm-started
     from the LP solution,
  4. independently validates every solution before it can enter the Pareto
     analysis, and
  5. writes tables, plots, logs and a Markdown research report.

No existing experiment, source file or result is modified.
"""

import contextlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis import (  # noqa: E402
    assign_pareto_flags,
    build_scenario_summary,
    cost_for_balance_targets,
    lambda_aggregate,
    lambda_sensitivity,
    select_best_configurations,
    verify_pareto_recomputation,
    write_report,
)
from pareto_objective import (  # noqa: E402
    calculate_balance_gradient,
    calculate_balance_objective,
)
from pareto_solver import solve_pareto_nco  # noqa: E402
from plots import generate_all_plots  # noqa: E402
from validation_utils import (  # noqa: E402
    FEASIBILITY_TOLERANCE,
    GRADIENT_TOLERANCE,
    TARGET_UTILIZATION,
    add_relative_metrics,
    evaluate_solution,
    failed_record,
    finite_difference_gradient_check,
    fingerprint_data,
)
from supply_chain_optimizer.optimization.data import (  # noqa: E402
    DEMAND_SCENARIOS,
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)


RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw_results"
TABLE_DIR = RESULTS_DIR / "tables"
PLOT_DIR = RESULTS_DIR / "plots"
REPORT_DIR = RESULTS_DIR / "reports"
LOG_DIR = RESULTS_DIR / "logs"

SCENARIOS = ("low", "expected", "high")
LAMBDAS = (
    100.0,
    500.0,
    1_000.0,
    2_500.0,
    5_000.0,
    10_000.0,
    25_000.0,
    50_000.0,
    100_000.0,
    250_000.0,
    500_000.0,
    1_000_000.0,
)

HORIZON_DAYS = 8
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6


def create_directories():
    for path in (
        RESULTS_DIR,
        RAW_DIR,
        TABLE_DIR,
        PLOT_DIR,
        REPORT_DIR,
        LOG_DIR,
    ):
        path.mkdir(parents=True, exist_ok=True)


def solve_with_log(function, log_path, **kwargs):
    """Capture verbose solver output and measure wall-clock runtime."""

    buffer = io.StringIO()
    start = time.perf_counter()

    with contextlib.redirect_stdout(buffer):
        solution = function(**kwargs)

    runtime = time.perf_counter() - start

    log_path.write_text(buffer.getvalue(), encoding="utf-8")

    return solution, runtime


def lambda_name(value):
    return f"{float(value):,.0f}".replace(",", "")


def write_csv(frame, path):
    frame.to_csv(path, index=False)


def main():
    create_directories()

    print("=" * 88)
    print("PARETO FRONTIER EXPERIMENT: OPERATING COST VS WAREHOUSE BALANCE")
    print("=" * 88)

    records = []
    utilization_rows = []
    utilization_daily_rows = []
    gradient_rows = []
    scenario_inputs = {}
    lp_solutions = {}
    lp_records = {}

    for scenario in SCENARIOS:
        print(f"\n[{scenario.upper()} DEMAND]")

        data = prepare_optimization_data(
            PROJECT_ROOT,
            horizon_days=HORIZON_DAYS,
            demand_scenario=scenario,
        )

        fingerprint = fingerprint_data(data)

        scenario_inputs[scenario] = {
            "demand_column": DEMAND_SCENARIOS[scenario],
            "total_demand": float(np.sum(data["demand"])),
            "fingerprint": fingerprint,
        }

        print(
            f"  Total demand: {scenario_inputs[scenario]['total_demand']:,.4f} "
            f"| fingerprint: {fingerprint[:16]}..."
        )

        lp_solution, lp_runtime = solve_with_log(
            solve_supply_chain_lp,
            LOG_DIR / f"{scenario}_lp_solver.log",
            data=data,
        )

        lp_record, _, util_summary, util_daily = evaluate_solution(
            scenario,
            "LP",
            "LP",
            0.0,
            lp_solution,
            data,
            lp_runtime,
            require_solver_feasible=False,
        )

        records.append(lp_record)
        utilization_rows.extend(util_summary)
        utilization_daily_rows.extend(util_daily)

        if not bool(lp_record["accepted"]):
            message = (
                f"LP baseline rejected for {scenario}: "
                f"{lp_record['rejection_reasons']}"
            )
            print(f"  ERROR: {message}")
            raise RuntimeError(message)

        print(
            "  LP accepted | operating="
            f"{lp_record['operating_cost']:,.4f} | variance="
            f"{lp_record['mean_cross_warehouse_variance']:.6f}"
        )

        lp_solutions[scenario] = lp_solution
        lp_records[scenario] = lp_record

        # -------------------------------------------------------------
        # Gradient verification before the main NCO runs.
        # -------------------------------------------------------------

        print("  Checking analytical gradient with finite differences...")

        for lam in LAMBDAS:
            check = finite_difference_gradient_check(
                data,
                calculate_balance_objective,
                calculate_balance_gradient,
                weight=lam,
                base_solution=lp_solution,
                samples_per_array=5,
                epsilon=1e-6,
                seed=int(lam),
            )

            gradient_rows.append({
                "scenario": scenario,
                "lambda_value": float(lam),
                "checks": int(check["checks"]),
                "points_checked": "|".join(check["points_checked"]),
                "max_relative_error": float(check["max_relative_error"]),
                "tolerance": float(check["tolerance"]),
                "passed": bool(check["passed"]),
            })

        scenario_checks = [row for row in gradient_rows if row["scenario"] == scenario]
        max_error = max(row["max_relative_error"] for row in scenario_checks)

        print(
            f"  Gradient max relative error: {max_error:.3e} "
            f"(tolerance {GRADIENT_TOLERANCE:g})"
        )

        gradient_log = LOG_DIR / f"{scenario}_gradient_checks.log"
        gradient_log.write_text(
            "\n".join(
                (
                    f"lambda={row['lambda_value']:g} checks={row['checks']} "
                    f"max_relative_error={row['max_relative_error']:.6e} "
                    f"tolerance={row['tolerance']:.1e} "
                    f"passed={row['passed']}"
                )
                for row in scenario_checks
            ) + "\n",
            encoding="utf-8",
        )

        failed_gradient = [
            row["lambda_value"]
            for row in scenario_checks
            if not row["passed"]
        ]

        if failed_gradient:
            print(
                "  WARNING: gradient check failed for lambdas: "
                + ", ".join(f"{value:g}" for value in failed_gradient)
            )

        # -------------------------------------------------------------
        # NCO runs. Each lambda is warm-started from the same LP solution.
        # -------------------------------------------------------------

        for lam in LAMBDAS:
            name = f"NCO_lambda_{lambda_name(lam)}"

            print(f"  NCO lambda={lam:>10,.0f} ... ", end="", flush=True)

            objective = partial(
                calculate_balance_objective,
                balance_weight=lam,
            )
            gradient = partial(
                calculate_balance_gradient,
                balance_weight=lam,
            )

            try:
                solution, runtime = solve_with_log(
                    solve_pareto_nco,
                    LOG_DIR / f"{scenario}_lambda_{lambda_name(lam)}_solver.log",
                    data=data,
                    objective_function=objective,
                    gradient_function=gradient,
                    max_iterations=MAX_ITERATIONS,
                    tolerance=SOLVER_TOLERANCE,
                    initial_solution=lp_solution,
                )

                record, _, summary, daily = evaluate_solution(
                    scenario,
                    name,
                    "NCO",
                    lam,
                    solution,
                    data,
                    runtime,
                    require_solver_feasible=True,
                )

                utilization_rows.extend(summary)
                utilization_daily_rows.extend(daily)

            except Exception as error:  # noqa: BLE001 - record, never hide failures
                record = failed_record(
                    scenario,
                    name,
                    "NCO",
                    lam,
                    error,
                )

            records.append(record)

            print(
                f"status={record['status']} | success={record['solver_success']} | "
                f"iterations={record['iterations']} | "
                f"runtime={float(record['runtime_seconds']):.2f}s"
            )

    raw_frame = pd.DataFrame(records)

    # Relative metrics are computed against each scenario's LP baseline.
    for scenario in SCENARIOS:
        mask = raw_frame["scenario"] == scenario
        raw_frame.loc[mask] = add_relative_metrics(
            raw_frame.loc[mask],
            lp_records[scenario],
        )

    flagged = assign_pareto_flags(raw_frame)
    accepted_mask = (
        flagged["accepted"].astype(bool)
        & (flagged["status"] == "accepted")
    )
    valid = flagged[accepted_mask].copy()
    # Keep the full column schema even when nothing is rejected, so the
    # rejected-runs deliverable always has a parseable header.
    rejected = flagged[~accepted_mask].copy()

    best = select_best_configurations(valid)
    targets = cost_for_balance_targets(valid)
    aggregates = lambda_aggregate(valid)
    summary = build_scenario_summary(valid, best)
    verification = verify_pareto_recomputation(valid, flagged)

    utilization = pd.DataFrame(utilization_rows)
    utilization_daily = pd.DataFrame(utilization_daily_rows)
    gradients = pd.DataFrame(gradient_rows)

    # -----------------------------------------------------------------
    # Write all deliverables.
    # -----------------------------------------------------------------

    write_csv(flagged, RAW_DIR / "raw_results.csv")
    write_csv(valid, RAW_DIR / "valid_results.csv")
    write_csv(rejected, RAW_DIR / "rejected_runs.csv")
    write_csv(utilization_daily, RAW_DIR / "warehouse_utilization_daily.csv")

    write_csv(lambda_sensitivity(valid), TABLE_DIR / "lambda_sensitivity.csv")
    write_csv(aggregates, TABLE_DIR / "lambda_aggregate.csv")
    write_csv(valid[valid["pareto_optimal"]], TABLE_DIR / "pareto_optimal.csv")
    write_csv(best, TABLE_DIR / "best_configurations.csv")
    write_csv(targets, TABLE_DIR / "cost_for_balance_targets.csv")
    write_csv(summary, TABLE_DIR / "scenario_summary.csv")
    write_csv(utilization, TABLE_DIR / "warehouse_utilization.csv")
    write_csv(gradients, TABLE_DIR / "gradient_checks.csv")

    metadata = {
        "experiment": "nco_pareto_analysis",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "horizon_days": HORIZON_DAYS,
        "target_utilization": TARGET_UTILIZATION,
        "max_iterations": MAX_ITERATIONS,
        "solver_tolerance": SOLVER_TOLERANCE,
        "feasibility_tolerance": FEASIBILITY_TOLERANCE,
        "lambdas": [float(value) for value in LAMBDAS],
        "scenarios": scenario_inputs,
        "network": {
            "suppliers": len(data["suppliers"]),
            "warehouses": len(data["warehouses"]),
            "stores": len(data["stores"]),
            "products": len(data["products"]),
            "days": HORIZON_DAYS,
        },
        "gradient_checks": gradient_rows,
        "counts": {
            "raw_runs": int(len(flagged)),
            "valid_runs": int(len(valid)),
            "rejected_or_failed_runs": int(len(rejected)),
            "accepted_lp_runs": int(
                (
                    (flagged["method"] == "LP")
                    & flagged["accepted"].astype(bool)
                ).sum()
            ),
            "accepted_nco_runs": int(
                (
                    (flagged["method"] == "NCO")
                    & flagged["accepted"].astype(bool)
                ).sum()
            ),
        },
        "pareto_verification": verification,
        "selection_criteria": {
            "A": "Minimum additional operating cost among NCO runs.",
            "B": "Maximum variance reduction among NCO runs.",
            "C": "Maximum variance reduction among NCO runs with cost increase <= 0.1%.",
            "D": "Maximum variance reduction among NCO runs with cost increase <= 0.5%.",
            "E": "Minimum normalized L1 distance to the utopia point on the combined Pareto frontier.",
        },
    }

    (RESULTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    verification_log = LOG_DIR / "pareto_verification.log"
    verification_log.write_text(
        json.dumps(verification, indent=2, default=str),
        encoding="utf-8",
    )

    write_report(
        REPORT_DIR / "pareto_report.md",
        flagged,
        best,
        targets,
        aggregates,
        summary,
        metadata,
        gradients,
        valid,
        verification,
    )

    generate_all_plots(valid, utilization_daily, PLOT_DIR)

    print("\n" + "=" * 88)
    print("EXPERIMENT COMPLETE")
    print("=" * 88)
    print(f"  Raw runs:       {len(flagged)}")
    print(f"  Valid runs:     {len(valid)}")
    print(f"  Rejected/failed:{len(rejected):>4}")
    print(f"  Pareto issues:  {verification['n_issues']}")
    print(f"  Results:        {RESULTS_DIR}")


if __name__ == "__main__":
    main()
