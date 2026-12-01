#!/usr/bin/env python
"""Part 2: experimental cross-warehouse load-balancing NCO objective."""

import contextlib
import io
import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

from alternative_objective import (  # noqa: E402
    calculate_load_balance_gradient,
    calculate_load_balance_objective,
)
from custom_solver import solve_supply_chain_custom  # noqa: E402
from experiment_utils import (  # noqa: E402
    RESULTS_COLUMNS,
    TARGET_UTILIZATION,
    comparison_table,
    evaluate_solution,
    failed_record,
    markdown_table,
)
from supply_chain_optimizer.optimization.data import (  # noqa: E402
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)


OUTPUT_DIR = EXPERIMENT_DIR / "results" / "alternative_objective"
LAMBDA_RESULTS = (
    EXPERIMENT_DIR
    / "results"
    / "lambda_sensitivity"
    / "lambda_sensitivity_all.csv"
)

HORIZON_DAYS = 8
DEMAND_SCENARIO = "high"
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6

# The LP cross-warehouse variance is about 0.00244, so these weights
# correspond to penalties of roughly 2.4, 24.4, 244 and 2443.
ALTERNATIVE_WEIGHTS = (1000.0, 10000.0, 100000.0, 1000000.0)

MEANINGFUL_OPERATING_REDUCTION = 0.001
MEANINGFUL_BALANCE_REDUCTION = 0.10
MAX_COST_WORSENING_FOR_BALANCE = 0.001


def solve_with_log(function, **kwargs):
    """Run a solver while capturing its verbose output."""

    buffer = io.StringIO()
    start = time.perf_counter()

    with contextlib.redirect_stdout(buffer):
        solution = function(**kwargs)

    runtime = time.perf_counter() - start
    return solution, runtime, buffer.getvalue()


def pct_change(value, baseline):
    """Return percentage change, guarding against division by zero."""

    if abs(baseline) <= 1e-15:
        return float("nan")

    return float((value - baseline) / baseline * 100.0)


def write_report(
    path,
    data,
    lp_record,
    existing_valid,
    alternative_frame,
    combined_valid,
    tradeoff_rows,
    best_alternative,
):
    combined_table = comparison_table(combined_valid)

    tradeoff_table = markdown_table(
        [
            "Run",
            "Weight",
            "Operating cost change %",
            "Util. MAE change %",
            "Variance change %",
            "Shortage change",
            "Meaningful?",
        ],
        [
            [
                item["run"],
                f"{item['weight']:g}",
                f"{item['operating_change_percent']:+.6f}",
                f"{item['utilization_mae_change_percent']:+.6f}",
                f"{item['variance_change_percent']:+.6f}",
                f"{item['shortage_change']:+.6f}",
                "yes" if item["meaningful"] else "no",
            ]
            for item in tradeoff_rows
        ],
    )

    rejected = alternative_frame[
        ~alternative_frame["accepted"].astype(bool)
    ]

    if rejected.empty:
        rejected_text = (
            "None of the alternative-objective runs was rejected or failed."
        )
    else:
        rejected_text = "\n".join(
            f"- **{row.run}**: {row.rejection_reasons} "
            f"(solver message: {row.solver_message}; "
            f"iterations: {row.iterations})."
            for row in rejected.itertuples()
        )

    if best_alternative is None:
        conclusion = (
            "No valid alternative-objective solution was produced. "
            "The LP baseline and the existing NCO results remain the "
            "only valid evidence."
        )
    else:
        conclusion = (
            f"The best alternative-objective run by operating cost is "
            f"**{best_alternative['run']}** (weight "
            f"{best_alternative['weight']:g}). It has operating cost "
            f"{best_alternative['operating_cost']:,.4f}, shortage "
            f"{best_alternative['total_shortage']:,.6f}, utilization MAE "
            f"{best_alternative['utilization_target_mae']:.6f}, mean "
            f"cross-warehouse variance "
            f"{best_alternative['mean_cross_warehouse_variance']:.6f}, "
            f"and regularization penalty "
            f"{best_alternative['regularizer_weighted']:,.6f}. The LP "
            f"baseline operating cost is {lp_record['operating_cost']:,.4f} "
            f"and its mean cross-warehouse variance is "
            f"{lp_record['mean_cross_warehouse_variance']:.6f}. "
            f"The measured trade-off is reported above; no claim of NCO "
            f"superiority is made unless it is directly supported by these "
            f"numbers."
        )

    report = f"""# Part 2: Alternative Warehouse Load-Balancing Objective

## Setup

- Demand scenario: `{data['demand_scenario']}`
- Horizon: {data['horizon_days']} days
- Total high-demand units: {data['demand'].sum():,.4f}
- Target utilization for reporting: {TARGET_UTILIZATION}
- Maximum iterations: {MAX_ITERATIONS}
- Solver tolerance: {SOLVER_TOLERANCE:g}
- NCO warm start: feasible LP solution
- Alternative weights: {", ".join(f"{value:g}" for value in ALTERNATIVE_WEIGHTS)}

The existing objective was **not** replaced. The production objective remains
`operating costs + lambda * sum((utilization^2 - 0.45^2)^2)`.

The experimental alternative objective is:

`operating costs + weight * mean_t Var_w(utilization[w, t])`

where `utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]`.
It penalizes imbalance across warehouses, not deviation from 0.45.

The weights were chosen after measuring the LP variance scale: the LP mean
daily cross-warehouse variance is about
{lp_record['mean_cross_warehouse_variance']:.6f}, so the four weights
correspond to penalties of roughly 2.4, 24.4, 244 and 2443 units.

## Combined comparison (valid runs)

{combined_table}

## Trade-off versus LP

A run is marked as a meaningful improvement only if it is valid and either:

- reduces operating cost by at least 0.1% versus LP, or
- reduces cross-warehouse variance by at least 10% versus LP while increasing
  operating cost by no more than 0.1% and without material shortage.

{tradeoff_table}

## Rejected or failed alternative runs

{rejected_text}

## Conclusion

{conclusion}
"""

    path.write_text(report, encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 82)
    print("PART 2: ALTERNATIVE WAREHOUSE LOAD-BALANCING OBJECTIVE")
    print("=" * 82)

    if not LAMBDA_RESULTS.exists():
        raise FileNotFoundError(
            "Part 1 results are required. Run "
            "run_lambda_sensitivity.py first. Missing: "
            f"{LAMBDA_RESULTS}"
        )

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

    if not lp_record["accepted"]:
        raise RuntimeError(
            "LP baseline is not feasible: "
            f"{lp_record['rejection_reasons']}"
        )

    print(
        f"LP: operating={lp_record['operating_cost']:,.4f} | "
        f"variance={lp_record['mean_cross_warehouse_variance']:.6f} | "
        f"utilization MAE={lp_record['utilization_target_mae']:.6f}"
    )

    part1_frame = pd.read_csv(LAMBDA_RESULTS)
    existing_all = part1_frame[
        part1_frame["experiment_family"] == "NCO target deviation"
    ].copy()
    existing_valid = existing_all[
        existing_all["accepted"].astype(bool)
    ].copy()

    print(
        f"Loaded Part 1 existing-objective runs: "
        f"{len(existing_all)} total, {len(existing_valid)} valid"
    )

    records = []
    utilizations = list(lp_utilization)
    validations = {"LP baseline": lp_validation}

    print("\nRunning alternative load-balancing NCO weights...")

    for weight in ALTERNATIVE_WEIGHTS:
        name = f"NCO load-balance w={weight:g}"
        print(f"\n  {name} ...")

        objective_function = partial(
            calculate_load_balance_objective,
            balance_weight=weight,
            target_utilization=TARGET_UTILIZATION,
        )
        gradient_function = partial(
            calculate_load_balance_gradient,
            balance_weight=weight,
            target_utilization=TARGET_UTILIZATION,
        )

        try:
            solution, runtime, log = solve_with_log(
                solve_supply_chain_custom,
                data=data,
                objective_function=objective_function,
                gradient_function=gradient_function,
                max_iterations=MAX_ITERATIONS,
                tolerance=SOLVER_TOLERANCE,
                initial_solution=lp_solution,
            )
            record, validation, utilization = evaluate_solution(
                name=name,
                experiment_family="NCO load balancing",
                regularizer_type="cross_warehouse_variance",
                weight=weight,
                solution=solution,
                data=data,
                runtime=runtime,
                regularizer_key="utilization_variance",
                weighted_regularizer_key=(
                    "weighted_utilization_variance"
                ),
                require_sparse_feasible=True,
            )
            validations[name] = validation
        except Exception as error:  # noqa: BLE001
            runtime = 0.0
            log = ""
            record = failed_record(
                name,
                "NCO load balancing",
                "cross_warehouse_variance",
                weight,
                runtime,
                error,
            )

        log_path = OUTPUT_DIR / f"nco_load_balance_{weight:g}_solver.log"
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

    alternative_frame = pd.DataFrame(records)[RESULTS_COLUMNS]
    alternative_frame.to_csv(
        OUTPUT_DIR / "alternative_objective_all.csv",
        index=False,
    )

    alternative_valid = alternative_frame[
        alternative_frame["accepted"].astype(bool)
    ].copy()
    alternative_valid.to_csv(
        OUTPUT_DIR / "alternative_objective_valid.csv",
        index=False,
    )

    utilization_frame = pd.DataFrame(utilizations)
    if not utilization_frame.empty:
        utilization_frame.to_csv(
            OUTPUT_DIR / "warehouse_utilization.csv",
            index=False,
        )

    lp_frame = pd.DataFrame([lp_record])[RESULTS_COLUMNS]
    combined_all = pd.concat(
        [lp_frame, existing_all, alternative_frame],
        ignore_index=True,
    )
    combined_all.to_csv(
        OUTPUT_DIR / "combined_comparison_all.csv",
        index=False,
    )

    combined_valid = combined_all[
        combined_all["accepted"].astype(bool)
    ].copy()
    combined_valid.to_csv(
        OUTPUT_DIR / "combined_comparison_valid.csv",
        index=False,
    )

    print("\n" + "=" * 100)
    print("COMBINED VALID COMPARISON")
    print("=" * 100)
    print(combined_valid[[
        "run",
        "experiment_family",
        "regularization_weight",
        "operating_cost",
        "total_shortage",
        "fulfilment_rate_percent",
        "utilization_target_mae",
        "mean_cross_warehouse_variance",
        "regularizer_weighted",
        "runtime_seconds",
        "iterations",
    ]].to_string(index=False, float_format=lambda value: f"{value:,.6f}"))

    lp_operating = float(lp_record["operating_cost"])
    lp_utilization_mae = float(lp_record["utilization_target_mae"])
    lp_variance = float(lp_record["mean_cross_warehouse_variance"])
    lp_shortage = float(lp_record["total_shortage"])

    tradeoff_rows = []

    for row in alternative_valid.itertuples():
        operating_change = pct_change(
            row.operating_cost, lp_operating
        )
        utilization_change = pct_change(
            row.utilization_target_mae, lp_utilization_mae
        )
        variance_change = pct_change(
            row.mean_cross_warehouse_variance, lp_variance
        )
        shortage_change = row.total_shortage - lp_shortage

        shortage_ok = shortage_change <= 1e-3

        meaningful = shortage_ok and (
            operating_change <= -MEANINGFUL_OPERATING_REDUCTION * 100.0
            or (
                variance_change
                <= -MEANINGFUL_BALANCE_REDUCTION * 100.0
                and operating_change
                <= MAX_COST_WORSENING_FOR_BALANCE * 100.0
            )
        )

        tradeoff_rows.append({
            "run": row.run,
            "weight": row.regularization_weight,
            "operating_change_percent": operating_change,
            "utilization_mae_change_percent": utilization_change,
            "variance_change_percent": variance_change,
            "shortage_change": shortage_change,
            "meaningful": bool(meaningful),
        })

    print("\nAlternative-objective trade-off versus LP:")
    for item in tradeoff_rows:
        print(
            f"  {item['run']}: "
            f"operating {item['operating_change_percent']:+.6f}% | "
            f"util MAE {item['utilization_mae_change_percent']:+.6f}% | "
            f"variance {item['variance_change_percent']:+.6f}% | "
            f"shortage {item['shortage_change']:+.6f} | "
            f"meaningful={item['meaningful']}"
        )

    best_alternative = None

    if not alternative_valid.empty:
        best_row = alternative_valid.sort_values(
            ["operating_cost", "mean_cross_warehouse_variance"]
        ).iloc[0]
        best_alternative = {
            "run": best_row["run"],
            "weight": float(best_row["regularization_weight"]),
            "operating_cost": float(best_row["operating_cost"]),
            "total_shortage": float(best_row["total_shortage"]),
            "utilization_target_mae": float(
                best_row["utilization_target_mae"]
            ),
            "mean_cross_warehouse_variance": float(
                best_row["mean_cross_warehouse_variance"]
            ),
            "regularizer_weighted": float(
                best_row["regularizer_weighted"]
            ),
        }

    metadata = {
        "part": "alternative_objective",
        "demand_scenario": DEMAND_SCENARIO,
        "horizon_days": HORIZON_DAYS,
        "total_demand": float(data["demand"].sum()),
        "target_utilization": TARGET_UTILIZATION,
        "max_iterations": MAX_ITERATIONS,
        "solver_tolerance": SOLVER_TOLERANCE,
        "alternative_weights": list(ALTERNATIVE_WEIGHTS),
        "alternative_penalty": (
            "mean_t Var_w(inventory[w, :, t].sum() / capacity[w])"
        ),
        "production_objective_replaced": False,
        "lp_warm_start_used": True,
        "lp_baseline": {
            "operating_cost": lp_record["operating_cost"],
            "total_shortage": lp_record["total_shortage"],
            "fulfilment_rate_percent": lp_record[
                "fulfilment_rate_percent"
            ],
            "utilization_target_mae": lp_record[
                "utilization_target_mae"
            ],
            "mean_cross_warehouse_variance": lp_record[
                "mean_cross_warehouse_variance"
            ],
            "runtime_seconds": lp_runtime,
            "iterations": lp_record["iterations"],
        },
        "tradeoff_rows": tradeoff_rows,
        "best_alternative_by_operating_cost": best_alternative,
        "validation": validations,
    }

    with open(
        OUTPUT_DIR / "alternative_objective_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=4, default=float)

    write_report(
        OUTPUT_DIR / "alternative_objective_report.md",
        data,
        lp_record,
        existing_valid,
        alternative_frame,
        combined_valid,
        tradeoff_rows,
        best_alternative,
    )

    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
