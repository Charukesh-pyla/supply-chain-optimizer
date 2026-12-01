#!/usr/bin/env python
"""Part 1: high-demand lambda sensitivity for the existing NCO objective."""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from experiment_utils import (  # noqa: E402
    RESULTS_COLUMNS,
    TARGET_UTILIZATION,
    comparison_table,
    evaluate_solution,
    failed_record,
    markdown_table,
    validate_solution,
)
from supply_chain_optimizer.optimization.data import (  # noqa: E402
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)
from supply_chain_optimizer.optimization.sparse_solver import (  # noqa: E402
    solve_supply_chain_sparse,
)


OUTPUT_DIR = EXPERIMENT_DIR / "results" / "lambda_sensitivity"

HORIZON_DAYS = 8
DEMAND_SCENARIO = "high"
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6
LAMBDAS = (10.0, 100.0, 1000.0, 10000.0)

# A run is treated as a meaningful improvement only if it lowers
# operating cost by at least 0.1%, or lowers utilization MAE by at
# least 10% without increasing operating cost by more than 0.1%.
MEANINGFUL_OPERATING_REDUCTION = 0.001
MEANINGFUL_UTILIZATION_REDUCTION = 0.10
MAX_COST_WORSENING_FOR_BALANCE = 0.001


def solve_with_log(function, **kwargs):
    """Run a solver while capturing its verbose output."""

    buffer = io.StringIO()
    start = time.perf_counter()

    with contextlib.redirect_stdout(buffer):
        solution = function(**kwargs)

    runtime = time.perf_counter() - start
    return solution, runtime, buffer.getvalue()


def write_report(
    path,
    data,
    lp_record,
    frame,
    improvement_rows,
    meaningful_overall,
):
    valid = frame[frame["accepted"].astype(bool)]
    table = comparison_table(valid)

    improvement_table = markdown_table(
        [
            "Run",
            "Weight",
            "Operating cost change %",
            "Util. MAE change %",
            "Regularizer penalty",
            "Meaningful?",
        ],
        [
            [
                item["run"],
                f"{item['weight']:g}",
                f"{item['operating_change_percent']:+.6f}",
                f"{item['utilization_mae_change_percent']:+.6f}",
                f"{item['regularizer_weighted']:,.6f}",
                "yes" if item["meaningful"] else "no",
            ]
            for item in improvement_rows
        ],
    )

    if meaningful_overall:
        decision = (
            "At least one existing-objective NCO run met the pre-defined "
            "meaningful-improvement threshold. Per the task instruction, "
            "the alternative objective should not replace or extend this "
            "comparison unless explicitly requested."
        )
    else:
        decision = (
            "No existing-objective NCO run met the pre-defined "
            "meaningful-improvement threshold. The existing objective is "
            "therefore not a meaningful improvement over LP in this "
            "high-demand setting, so the alternative load-balancing "
            "objective is justified for a separate test."
        )

    report = f"""# Part 1: High-Demand Lambda Sensitivity

## Setup

- Demand scenario: `{data['demand_scenario']}`
- Horizon: {data['horizon_days']} days
- Total high-demand units: {data['demand'].sum():,.4f}
- Target utilization: {TARGET_UTILIZATION}
- Maximum iterations: {MAX_ITERATIONS}
- Solver tolerance: {SOLVER_TOLERANCE:g}
- NCO warm start: feasible LP solution
- Lambda values: {", ".join(f"{value:g}" for value in LAMBDAS)}

The existing objective is unchanged: operating costs plus
`lambda * sum((utilization^2 - target^2)^2)`.

## Results (valid runs only)

{table}

## Improvement test

A run is counted as a meaningful improvement if it is valid and either:

- reduces operating cost by at least 0.1% versus LP, or
- reduces utilization MAE by at least 10% versus LP while increasing
  operating cost by no more than 0.1%.

{improvement_table}

## Decision

{decision}

## Rejected or failed runs

{_rejected_text(frame)}

## Output files

- `lambda_sensitivity_all.csv`
- `lambda_sensitivity_valid.csv`
- `warehouse_utilization.csv`
- `lambda_sensitivity_metadata.json`
- `lambda_sensitivity_report.md`
- `nco_lambda_*_solver.log`
"""

    path.write_text(report, encoding="utf-8")


def _rejected_text(frame):
    rejected = frame[~frame["accepted"].astype(bool)]

    if rejected.empty:
        return "None of the lambda runs was rejected or failed."

    lines = []

    for row in rejected.itertuples():
        lines.append(
            f"- **{row.run}**: {row.rejection_reasons} "
            f"(solver message: {row.solver_message}; "
            f"iterations: {row.iterations})."
        )

    return "\n".join(lines)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print("PART 1: HIGH-DEMAND LAMBDA SENSITIVITY (EXISTING NCO OBJECTIVE)")
    print("=" * 80)

    data = prepare_optimization_data(
        project_root=PROJECT_ROOT,
        horizon_days=HORIZON_DAYS,
        demand_scenario=DEMAND_SCENARIO,
    )

    print(f"Scenario: {data['demand_scenario']}")
    print(f"Horizon: {data['horizon_days']} days")
    print(f"Total demand: {data['demand'].sum():,.4f}")

    print("\nSolving LP baseline...")
    lp_solution, lp_runtime, lp_log = solve_with_log(
        solve_supply_chain_lp,
        data=data,
    )
    (OUTPUT_DIR / "lp_solver.log").write_text(lp_log, encoding="utf-8")

    lp_record, lp_validation, lp_utilization = evaluate_solution(
        name="LP baseline",
        experiment_family="LP",
        regularizer_type="none (LP)",
        weight=0.0,
        solution=lp_solution,
        data=data,
        runtime=lp_runtime,
        regularizer_key="nonconvex_regularizer",
        weighted_regularizer_key="weighted_nonconvex_cost",
        require_sparse_feasible=False,
    )

    print(
        f"LP: status={lp_record['status']} | "
        f"operating={lp_record['operating_cost']:,.4f} | "
        f"runtime={lp_runtime:.2f}s"
    )

    if not lp_record["accepted"]:
        raise RuntimeError(
            "LP baseline is not feasible: "
            f"{lp_record['rejection_reasons']}"
        )

    records = [lp_record]
    utilizations = list(lp_utilization)
    validations = {"LP baseline": lp_validation}

    print("\nRunning existing-objective NCO lambdas...")

    for weight in LAMBDAS:
        name = f"NCO target-dev w={weight:g}"
        print(f"\n  {name} ...")

        try:
            solution, runtime, log = solve_with_log(
                solve_supply_chain_sparse,
                data=data,
                nonconvex_weight=weight,
                target_utilization=TARGET_UTILIZATION,
                max_iterations=MAX_ITERATIONS,
                tolerance=SOLVER_TOLERANCE,
                initial_solution=lp_solution,
            )
            record, validation, utilization = evaluate_solution(
                name=name,
                experiment_family="NCO target deviation",
                regularizer_type="target_deviation",
                weight=weight,
                solution=solution,
                data=data,
                runtime=runtime,
                regularizer_key="nonconvex_regularizer",
                weighted_regularizer_key="weighted_nonconvex_cost",
                require_sparse_feasible=True,
            )
            validations[name] = validation
        except Exception as error:  # noqa: BLE001
            runtime = 0.0
            log = ""
            record = failed_record(
                name,
                "NCO target deviation",
                "target_deviation",
                weight,
                runtime,
                error,
            )

        log_path = OUTPUT_DIR / f"nco_lambda_{weight:g}_solver.log"
        log_path.write_text(log, encoding="utf-8")

        records.append(record)
        utilizations.extend(utilization)

        print(
            f"  status={record['status']} | "
            f"success={record['solver_success']} | "
            f"iterations={record['iterations']} | "
            f"runtime={runtime:.2f}s"
        )

        if not record["accepted"]:
            print(f"  REJECTED: {record['rejection_reasons']}")

    frame = pd.DataFrame(records)[RESULTS_COLUMNS]

    all_path = OUTPUT_DIR / "lambda_sensitivity_all.csv"
    frame.to_csv(all_path, index=False)

    valid = frame[frame["accepted"].astype(bool)].copy()
    valid.to_csv(
        OUTPUT_DIR / "lambda_sensitivity_valid.csv",
        index=False,
    )

    utilization_frame = pd.DataFrame(utilizations)
    if not utilization_frame.empty:
        utilization_frame.to_csv(
            OUTPUT_DIR / "warehouse_utilization.csv",
            index=False,
        )

    print("\n" + "=" * 80)
    print("VALID LAMBDA RESULTS")
    print("=" * 80)
    print(valid[[
        "run",
        "regularization_weight",
        "operating_cost",
        "total_shortage",
        "fulfilment_rate_percent",
        "utilization_target_mae",
        "regularizer_weighted",
        "runtime_seconds",
        "iterations",
    ]].to_string(index=False, float_format=lambda value: f"{value:,.6f}"))

    lp_operating = float(lp_record["operating_cost"])
    lp_utilization_mae = float(lp_record["utilization_target_mae"])

    improvement_rows = []
    nco_valid = valid[valid["experiment_family"] == "NCO target deviation"]

    for row in nco_valid.itertuples():
        operating_change = (
            (row.operating_cost - lp_operating) / lp_operating
        )
        utilization_change = (
            (row.utilization_target_mae - lp_utilization_mae)
            / lp_utilization_mae
        )

        shortage_ok = (
            row.total_shortage
            <= float(lp_record["total_shortage"]) + 1e-3
        )

        meaningful = shortage_ok and (
            operating_change <= -MEANINGFUL_OPERATING_REDUCTION
            or (
                utilization_change
                <= -MEANINGFUL_UTILIZATION_REDUCTION
                and operating_change
                <= MAX_COST_WORSENING_FOR_BALANCE
            )
        )

        improvement_rows.append({
            "run": row.run,
            "weight": row.regularization_weight,
            "operating_change_percent": operating_change * 100.0,
            "utilization_mae_change_percent": utilization_change * 100.0,
            "regularizer_weighted": row.regularizer_weighted,
            "meaningful": bool(meaningful),
        })

    meaningful_overall = any(
        item["meaningful"] for item in improvement_rows
    )

    print("\nImprovement versus LP:")
    for item in improvement_rows:
        print(
            f"  {item['run']}: "
            f"operating {item['operating_change_percent']:+.6f}% | "
            f"utilization MAE "
            f"{item['utilization_mae_change_percent']:+.6f}% | "
            f"meaningful={item['meaningful']}"
        )

    print(
        "\nMeaningful improvement found: "
        f"{meaningful_overall}"
    )

    metadata = {
        "part": "lambda_sensitivity",
        "demand_scenario": DEMAND_SCENARIO,
        "horizon_days": HORIZON_DAYS,
        "total_demand": float(data["demand"].sum()),
        "target_utilization": TARGET_UTILIZATION,
        "max_iterations": MAX_ITERATIONS,
        "solver_tolerance": SOLVER_TOLERANCE,
        "lambdas": list(LAMBDAS),
        "lp_warm_start_used": True,
        "meaningful_improvement_definition": {
            "operating_cost_reduction_at_least": (
                MEANINGFUL_OPERATING_REDUCTION
            ),
            "utilization_mae_reduction_at_least": (
                MEANINGFUL_UTILIZATION_REDUCTION
            ),
            "max_operating_cost_worsening_for_balance": (
                MAX_COST_WORSENING_FOR_BALANCE
            ),
        },
        "lp_baseline": {
            "accepted": bool(lp_record["accepted"]),
            "operating_cost": lp_record["operating_cost"],
            "total_shortage": lp_record["total_shortage"],
            "fulfilment_rate_percent": lp_record[
                "fulfilment_rate_percent"
            ],
            "utilization_target_mae": lp_record[
                "utilization_target_mae"
            ],
            "runtime_seconds": lp_runtime,
            "iterations": lp_record["iterations"],
        },
        "improvement_rows": improvement_rows,
        "meaningful_improvement_found": bool(meaningful_overall),
        "validation": validations,
    }

    with open(
        OUTPUT_DIR / "lambda_sensitivity_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=4, default=float)

    write_report(
        OUTPUT_DIR / "lambda_sensitivity_report.md",
        data,
        lp_record,
        frame,
        improvement_rows,
        meaningful_overall,
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
