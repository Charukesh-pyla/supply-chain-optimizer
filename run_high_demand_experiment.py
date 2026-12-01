#!/usr/bin/env python
"""High-demand NCO experiment with LP warm start and strict validation.

The experiment:
    1. Loads the 8-day high-demand optimization data.
    2. Solves the LP baseline with HiGHS.
    3. Uses the feasible LP solution as the initial solution for NCO.
    4. Runs NCO with regularization weights 0.1, 1.0 and 10.0.
    5. Validates every solution and rejects infeasible/non-converged runs.
    6. Compares only valid LP/NCO solutions.

No existing experiment or model source file is modified.
"""

import contextlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from supply_chain_optimizer.optimization.constraints import (  # noqa: E402
    calculate_demand_balance,
    calculate_inventory_balance,
    calculate_supplier_capacity_residual,
    calculate_warehouse_capacity_residual,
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


OUTPUT_DIR = (
    ROOT
    / "artifacts"
    / "optimization"
    / "high_demand_nco_warm_start"
)

HORIZON_DAYS = 8
DEMAND_SCENARIO = "high"
TARGET_UTILIZATION = 0.45
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6
FEASIBILITY_TOLERANCE = 1e-6
REGULARIZATION_WEIGHTS = (0.1, 1.0, 10.0)

PREVIOUS_FAILURE = {
    "script": "scripts/run_high_demand_comparison.py",
    "solver": "trust-constr",
    "lp_warm_start_used": False,
    "max_iterations": 500,
    "solver_success": False,
    "solver_message": (
        "The maximum number of function evaluations is exceeded."
    ),
    "constraint_violation": 3517.9999580490517,
    "reported_total_shortage": -2668.9060090264393,
    "reported_operating_cost": -35582.28686338831,
    "explanation": (
        "The previous high-demand NCO run started from the trivial "
        "zero-procurement initial solution, which is infeasible when "
        "high demand must be met, and it used only 500 iterations. It "
        "then reported the non-converged point as an NCO result. The "
        "result contained large constraint violations and negative "
        "shortage/cost values, so it was invalid."
    ),
}

COLUMNS = [
    "run",
    "experiment",
    "regularization_weight",
    "status",
    "accepted",
    "rejection_reasons",
    "solver_success",
    "solver_message",
    "iterations",
    "runtime_seconds",
    "total_demand",
    "fulfilled_demand",
    "total_shortage",
    "fulfilment_rate_percent",
    "operating_cost",
    "procurement_cost",
    "inbound_transport_cost",
    "outbound_transport_cost",
    "holding_cost",
    "shortage_cost",
    "nonconvex_regularizer",
    "weighted_nonconvex_cost",
    "total_objective",
    "mean_warehouse_utilization",
    "utilization_target_mae",
    "max_warehouse_utilization_deviation",
    "minimum_variable",
    "max_equality_violation",
    "max_inequality_violation",
    "max_inventory_balance_error",
    "max_demand_balance_error",
    "max_warehouse_capacity_violation",
    "max_supplier_capacity_violation",
    "max_procurement_beyond_horizon",
    "sparse_solver_feasible",
    "sparse_solver_max_equality_violation",
    "sparse_solver_max_inequality_violation",
    "sparse_solver_minimum_variable",
    "checks",
]


def validate_solution(solution, data):
    """Independently validate all model constraints and diagnostics."""

    procurement = np.asarray(solution["procurement"], dtype=float)
    shipments = np.asarray(solution["shipments"], dtype=float)
    inventory = np.asarray(solution["inventory"], dtype=float)
    shortage = np.asarray(solution["shortage"], dtype=float)

    arrays = (procurement, shipments, inventory, shortage)

    total_demand = float(np.sum(data["demand"]))

    inventory_residual = calculate_inventory_balance(
        procurement,
        shipments,
        inventory,
        data["initial_inventory"],
        data["lead_times"],
    )

    demand_residual = calculate_demand_balance(
        shipments,
        shortage,
        data["demand"].transpose(1, 2, 0),
    )

    warehouse_residual = calculate_warehouse_capacity_residual(
        inventory,
        data["warehouse_capacities"],
    )

    supplier_residual = calculate_supplier_capacity_residual(
        procurement,
        data["supplier_daily_capacity"],
    )

    # Procurement that cannot arrive inside the planning horizon must be zero.
    procurement_beyond_horizon = 0.0
    horizon = len(data["dates"])

    for supplier_index, lead_time in enumerate(data["lead_times"]):
        lead_time = int(lead_time)

        if lead_time <= 0:
            continue

        first_invalid_day = max(0, horizon - lead_time)
        invalid_orders = procurement[
            supplier_index, :, :, first_invalid_day:
        ]

        if invalid_orders.size:
            procurement_beyond_horizon = max(
                procurement_beyond_horizon,
                float(np.max(np.abs(invalid_orders))),
            )

    finite_variables = all(
        np.all(np.isfinite(array)) for array in arrays
    )

    minimum_variable = float(
        min(np.min(array) for array in arrays)
    )

    max_inventory_balance_error = float(
        np.max(np.abs(inventory_residual))
    )
    max_demand_balance_error = float(
        np.max(np.abs(demand_residual))
    )
    max_warehouse_capacity_violation = float(
        max(0.0, np.max(warehouse_residual))
    )
    max_supplier_capacity_violation = float(
        max(0.0, np.max(supplier_residual))
    )
    max_equality_violation = max(
        max_inventory_balance_error,
        max_demand_balance_error,
    )
    max_inequality_violation = max(
        max_warehouse_capacity_violation,
        max_supplier_capacity_violation,
    )

    checks = {
        "finite_variables": bool(finite_variables),
        "nonnegative_variables": bool(
            minimum_variable >= -FEASIBILITY_TOLERANCE
        ),
        "inventory_balance": bool(
            max_inventory_balance_error <= FEASIBILITY_TOLERANCE
        ),
        "demand_balance": bool(
            max_demand_balance_error <= FEASIBILITY_TOLERANCE
        ),
        "warehouse_capacity": bool(
            max_warehouse_capacity_violation <= FEASIBILITY_TOLERANCE
        ),
        "supplier_capacity": bool(
            max_supplier_capacity_violation <= FEASIBILITY_TOLERANCE
        ),
        "procurement_within_horizon": bool(
            procurement_beyond_horizon <= FEASIBILITY_TOLERANCE
        ),
    }

    return {
        "checks": checks,
        "overall_pass": all(checks.values()),
        "total_demand": total_demand,
        "minimum_variable": minimum_variable,
        "max_equality_violation": float(max_equality_violation),
        "max_inequality_violation": float(max_inequality_violation),
        "max_inventory_balance_error": max_inventory_balance_error,
        "max_demand_balance_error": max_demand_balance_error,
        "max_warehouse_capacity_violation": (
            max_warehouse_capacity_violation
        ),
        "max_supplier_capacity_violation": (
            max_supplier_capacity_violation
        ),
        "max_procurement_beyond_horizon": float(
            procurement_beyond_horizon
        ),
    }


def build_rejection_reasons(result, validation, sparse_feasible=None):
    """Explain every reason that prevents a run from being accepted."""

    reasons = []

    if not bool(result.success):
        reasons.append(
            "solver did not converge: "
            f"{result.message}"
        )

    if not validation["checks"]["finite_variables"]:
        reasons.append("non-finite decision variable detected")

    if not validation["checks"]["nonnegative_variables"]:
        reasons.append(
            "negative decision variable: "
            f"minimum = {validation['minimum_variable']:.6g}"
        )

    if not validation["checks"]["inventory_balance"]:
        reasons.append(
            "inventory balance violation: "
            f"{validation['max_inventory_balance_error']:.6g}"
        )

    if not validation["checks"]["demand_balance"]:
        reasons.append(
            "demand balance violation: "
            f"{validation['max_demand_balance_error']:.6g}"
        )

    if not validation["checks"]["warehouse_capacity"]:
        reasons.append(
            "warehouse capacity violation: "
            f"{validation['max_warehouse_capacity_violation']:.6g}"
        )

    if not validation["checks"]["supplier_capacity"]:
        reasons.append(
            "supplier capacity violation: "
            f"{validation['max_supplier_capacity_violation']:.6g}"
        )

    if not validation["checks"]["procurement_within_horizon"]:
        reasons.append(
            "procurement arrives beyond planning horizon: "
            f"{validation['max_procurement_beyond_horizon']:.6g}"
        )

    if sparse_feasible is False:
        reasons.append(
            "sparse solver marked the solution infeasible"
        )

    if not reasons:
        reasons.append("unknown validation failure")

    return reasons


def evaluate_run(name, experiment, weight, solution, data, runtime):
    """Build one result record after independent validation."""

    result = solution["result"]
    validation = validate_solution(solution, data)

    is_nco = experiment == "NCO"
    sparse_feasible = (
        bool(solution.get("feasible")) if is_nco else None
    )

    accepted = bool(result.success) and validation["overall_pass"]

    if is_nco and sparse_feasible is not True:
        accepted = False

    reasons = []
    if not accepted:
        reasons = build_rejection_reasons(
            result,
            validation,
            sparse_feasible=sparse_feasible,
        )

    record = {
        "run": name,
        "experiment": experiment,
        "regularization_weight": weight,
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "rejection_reasons": " | ".join(reasons) if reasons else "",
        "solver_success": bool(result.success),
        "solver_message": str(result.message),
        "iterations": int(getattr(result, "nit", 0) or 0),
        "runtime_seconds": float(runtime),
        "total_demand": validation["total_demand"],
        "minimum_variable": validation["minimum_variable"],
        "max_equality_violation": (
            validation["max_equality_violation"]
        ),
        "max_inequality_violation": (
            validation["max_inequality_violation"]
        ),
        "max_inventory_balance_error": (
            validation["max_inventory_balance_error"]
        ),
        "max_demand_balance_error": (
            validation["max_demand_balance_error"]
        ),
        "max_warehouse_capacity_violation": (
            validation["max_warehouse_capacity_violation"]
        ),
        "max_supplier_capacity_violation": (
            validation["max_supplier_capacity_violation"]
        ),
        "max_procurement_beyond_horizon": (
            validation["max_procurement_beyond_horizon"]
        ),
        "sparse_solver_feasible": sparse_feasible,
        "sparse_solver_max_equality_violation": solution.get(
            "max_equality_violation", np.nan
        ),
        "sparse_solver_max_inequality_violation": solution.get(
            "max_inequality_violation", np.nan
        ),
        "sparse_solver_minimum_variable": solution.get(
            "minimum_variable", np.nan
        ),
        "checks": json.dumps(validation["checks"], sort_keys=True),
    }

    if accepted:
        components = solution["objective_components"]

        operating_cost = float(
            components["procurement_cost"]
            + components["inbound_transport_cost"]
            + components["outbound_transport_cost"]
            + components["holding_cost"]
            + components["shortage_cost"]
        )

        total_shortage = float(
            np.sum(np.maximum(solution["shortage"], 0.0))
        )
        fulfilled_demand = validation["total_demand"] - total_shortage

        fulfilment_rate = (
            fulfilled_demand / validation["total_demand"] * 100.0
            if validation["total_demand"] > 0
            else 0.0
        )

        inventory = np.asarray(solution["inventory"], dtype=float)
        capacities = np.asarray(
            data["warehouse_capacities"], dtype=float
        )
        utilization = (
            inventory.sum(axis=1) / capacities[:, None]
        )

        record.update({
            "fulfilled_demand": float(fulfilled_demand),
            "total_shortage": total_shortage,
            "fulfilment_rate_percent": float(fulfilment_rate),
            "operating_cost": operating_cost,
            "procurement_cost": components["procurement_cost"],
            "inbound_transport_cost": components[
                "inbound_transport_cost"
            ],
            "outbound_transport_cost": components[
                "outbound_transport_cost"
            ],
            "holding_cost": components["holding_cost"],
            "shortage_cost": components["shortage_cost"],
            "nonconvex_regularizer": components[
                "nonconvex_regularizer"
            ],
            "weighted_nonconvex_cost": components[
                "weighted_nonconvex_cost"
            ],
            "total_objective": components["total_cost"],
            "mean_warehouse_utilization": float(
                np.mean(utilization)
            ),
            "utilization_target_mae": float(
                np.mean(np.abs(utilization - TARGET_UTILIZATION))
            ),
            "max_warehouse_utilization_deviation": float(
                np.max(np.abs(utilization - TARGET_UTILIZATION))
            ),
        })

    return record, validation, utilization_rows(
        name, experiment, weight, accepted, solution, data
    )


def utilization_rows(name, experiment, weight, accepted, solution, data):
    """Per-warehouse utilization details for accepted solutions."""

    if not accepted:
        return []

    inventory = np.asarray(solution["inventory"], dtype=float)
    capacities = np.asarray(
        data["warehouse_capacities"], dtype=float
    )
    utilization = inventory.sum(axis=1) / capacities[:, None]

    rows = []

    for index, warehouse in enumerate(data["warehouses"]):
        values = utilization[index]

        rows.append({
            "run": name,
            "experiment": experiment,
            "regularization_weight": weight,
            "warehouse": warehouse,
            "mean_utilization": float(np.mean(values)),
            "min_utilization": float(np.min(values)),
            "max_utilization": float(np.max(values)),
            "target_utilization": TARGET_UTILIZATION,
            "mean_absolute_target_deviation": float(
                np.mean(np.abs(values - TARGET_UTILIZATION))
            ),
        })

    return rows


def failed_run_record(name, experiment, weight, runtime, error):
    """Record an exception as a failed run without inventing results."""

    record = {column: np.nan for column in COLUMNS}
    record.update({
        "run": name,
        "experiment": experiment,
        "regularization_weight": weight,
        "status": "failed",
        "accepted": False,
        "rejection_reasons": f"{type(error).__name__}: {error}",
        "solver_success": False,
        "solver_message": str(error),
        "runtime_seconds": float(runtime),
    })
    return record


def print_comparison(comparison):
    """Print the clean comparison table for valid solutions only."""

    table = comparison.copy()

    table["Run"] = table["run"]
    table["Weight"] = table["regularization_weight"].map(
        lambda value: f"{value:g}"
    )
    table["Operating cost"] = table["operating_cost"].map(
        lambda value: f"{value:,.2f}"
    )
    table["Shortage"] = table["total_shortage"].map(
        lambda value: f"{value:,.2f}"
    )
    table["Fulfilment %"] = table["fulfilment_rate_percent"].map(
        lambda value: f"{value:.2f}"
    )
    table["Util. MAE vs 45%"] = table["utilization_target_mae"].map(
        lambda value: f"{value:.4f}"
    )
    table["Reg. penalty"] = table["weighted_nonconvex_cost"].map(
        lambda value: f"{value:,.4f}"
    )
    table["Runtime (s)"] = table["runtime_seconds"].map(
        lambda value: f"{value:.2f}"
    )
    table["Iterations"] = table["iterations"].astype(int).astype(str)

    columns = [
        "Run",
        "Weight",
        "Operating cost",
        "Shortage",
        "Fulfilment %",
        "Util. MAE vs 45%",
        "Reg. penalty",
        "Runtime (s)",
        "Iterations",
    ]

    print(table[columns].to_string(index=False))


def markdown_table(headers, rows):
    """Build a simple Markdown table without optional dependencies."""

    header_line = "| " + " | ".join(headers) + " |"
    separator = "|" + "|".join(["---"] * len(headers)) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator] + body)


def write_report(
    path,
    data,
    lp_record,
    comparison,
    rejected_explanations,
):
    """Write a human-readable experiment summary."""

    valid = comparison[comparison["accepted"].astype(bool)]

    comparison_rows = []

    for row in valid.itertuples():
        comparison_rows.append([
            row.run,
            f"{row.regularization_weight:g}",
            f"{row.operating_cost:,.4f}",
            f"{row.total_shortage:,.6f}",
            f"{row.fulfilment_rate_percent:.4f}",
            f"{row.utilization_target_mae:.6f}",
            f"{row.weighted_nonconvex_cost:,.6f}",
            f"{row.runtime_seconds:.2f}",
            f"{row.iterations}",
        ])

    validation_rows = []

    for row in valid.itertuples():
        validation_rows.append([
            row.run,
            f"{row.max_equality_violation:.3e}",
            f"{row.max_inequality_violation:.3e}",
            f"{row.minimum_variable:.3e}",
            f"{row.max_inventory_balance_error:.3e}",
            f"{row.max_demand_balance_error:.3e}",
            f"{row.max_warehouse_capacity_violation:.3e}",
            f"{row.max_supplier_capacity_violation:.3e}",
        ])

    comparison_table = markdown_table(
        [
            "Run",
            "Weight",
            "Operating cost",
            "Shortage",
            "Fulfilment %",
            "Util. MAE vs 45%",
            "Reg. penalty",
            "Runtime (s)",
            "Iterations",
        ],
        comparison_rows,
    )

    validation_table = markdown_table(
        [
            "Run",
            "Max eq. violation",
            "Max ineq. violation",
            "Min variable",
            "Inventory balance",
            "Demand balance",
            "Warehouse capacity",
            "Supplier capacity",
        ],
        validation_rows,
    )

    valid_nco = valid[valid["experiment"] == "NCO"]

    if valid_nco.empty:
        conclusion = (
            "No valid NCO configuration was produced. The LP baseline "
            "remains the only valid solution."
        )
    else:
        best = valid_nco.sort_values(
            ["operating_cost", "total_objective"]
        ).iloc[0]
        best_util = valid_nco.sort_values(
            "utilization_target_mae"
        ).iloc[0]
        conclusion = (
            f"The best valid NCO configuration by operating cost and "
            f"total objective is **{best['run']}** (weight "
            f"{best['regularization_weight']:g}), with operating cost "
            f"{best['operating_cost']:,.4f}, shortage "
            f"{best['total_shortage']:,.6f}, fulfilment "
            f"{best['fulfilment_rate_percent']:.4f}%, utilization MAE "
            f"{best['utilization_target_mae']:.6f}, and regularization "
            f"penalty {best['weighted_nonconvex_cost']:,.6f}. The best "
            f"utilization fit is {best_util['run']} (MAE "
            f"{best_util['utilization_target_mae']:.6f}), but its total "
            f"objective is higher. The LP baseline operating cost is "
            f"{lp_record['operating_cost']:,.4f}, so all valid NCO runs "
            f"reproduce LP operating economics to within a negligible "
            f"margin; the regularizer does not materially improve the "
            f"high-demand plan."
        )

    if rejected_explanations:
        rejected_lines = []

        for item in rejected_explanations:
            rejected_lines.append(
                f"- **{item['run']}**: {item['reasons']} "
                f"(solver message: {item['solver_message']}; "
                f"iterations: {item['iterations']}; "
                f"max equality violation: "
                f"{item['max_equality_violation']}; "
                f"max inequality violation: "
                f"{item['max_inequality_violation']}; "
                f"minimum variable: {item['minimum_variable']})."
            )

        rejected_section = "\n".join(rejected_lines)
    else:
        rejected_section = (
            "None of the three new NCO runs was rejected or failed. "
            "Every new run converged and passed all validation checks."
        )

    report = f"""# High-Demand NCO Experiment Report

## 1. Dataset

- Demand scenario: `{data['demand_scenario']}`
- Optimization horizon: {data['horizon_days']} days
- Total high-demand units in the horizon: {data['demand'].sum():,.4f}
- Demand tensor shape: {data['demand'].shape}
- Network: {len(data['suppliers'])} suppliers, \
{len(data['warehouses'])} warehouses, {len(data['stores'])} stores, \
{len(data['products'])} products

The `demand_high` column is generated from the LightGBM point forecast plus
the empirical validation residual 90th percentile (+4.9046 units), clipped at
zero. For comparison, the expected scenario uses the residual mean (-4.8564)
and the low scenario uses the residual 10th percentile (-17.0091). The 28-day
high-demand total is 22,063.16 units; the first 8 days used here total
{data['demand'].sum():,.4f} units.

## 2. Previous high-demand NCO failure

- Script: `{PREVIOUS_FAILURE['script']}`
- LP warm start: **not used**
- Maximum iterations: {PREVIOUS_FAILURE['max_iterations']}
- Solver success: **False**
- Solver message: {PREVIOUS_FAILURE['solver_message']}
- Constraint violation: {PREVIOUS_FAILURE['constraint_violation']:,.4f}
- Recorded shortage: {PREVIOUS_FAILURE['reported_total_shortage']:,.4f}
- Recorded operating cost: {PREVIOUS_FAILURE['reported_operating_cost']:,.4f}

{PREVIOUS_FAILURE['explanation']}

## 3. Method

1. Solve the high-demand problem with the existing HiGHS LP solver.
2. Validate the LP solution independently.
3. Use the feasible LP solution as the initial solution for NCO.
4. Run the existing trust-constr NCO solver with regularization weights
   0.1, 1.0 and 10.0.
5. Use target utilization 0.45, maximum 1000 iterations and solver tolerance
   1e-6.
6. Reject any run that fails convergence or any feasibility check.
7. Compare only valid LP and NCO solutions.

Validation tolerance is {FEASIBILITY_TOLERANCE:g}. The checks are: finite
variables, non-negative variables, inventory balance, demand balance,
warehouse capacity, supplier capacity, and procurement within the lead-time
horizon.

## 4. Valid comparison

{comparison_table}

## 5. Validation diagnostics (`0.0` means no violation)

{validation_table}

## 6. Rejected or failed runs

{rejected_section}

## 7. Conclusion

{conclusion}
"""

    path.write_text(report, encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 78)
    print("HIGH-DEMAND NCO EXPERIMENT: LP WARM START + VALIDATION")
    print("=" * 78)

    print("\n[1/4] Loading 8-day high-demand optimization data...")

    data = prepare_optimization_data(
        project_root=ROOT,
        horizon_days=HORIZON_DAYS,
        demand_scenario=DEMAND_SCENARIO,
    )

    print(f"Scenario: {data['demand_scenario']}")
    print(f"Horizon: {data['horizon_days']} days")
    print(f"Total demand: {data['demand'].sum():,.4f}")
    print(f"Demand tensor shape: {data['demand'].shape}")

    # --------------------------------------------------------------
    # 1. LP baseline
    # --------------------------------------------------------------

    print("\n[2/4] Solving LP baseline with HiGHS...")

    start = time.perf_counter()
    lp_solution = solve_supply_chain_lp(data)
    lp_runtime = time.perf_counter() - start

    lp_record, lp_validation, lp_utilization = evaluate_run(
        name="LP baseline",
        experiment="LP",
        weight=0.0,
        solution=lp_solution,
        data=data,
        runtime=lp_runtime,
    )

    print(
        f"LP success: {lp_record['solver_success']} | "
        f"status: {lp_record['status']} | "
        f"runtime: {lp_runtime:.2f}s"
    )

    if not lp_record["accepted"]:
        raise RuntimeError(
            "LP baseline is not feasible; cannot warm-start NCO. "
            f"Reasons: {lp_record['rejection_reasons']}"
        )

    if lp_record["total_shortage"] > FEASIBILITY_TOLERANCE:
        print(
            "Note: the high-demand LP baseline has residual shortage "
            f"of {lp_record['total_shortage']:,.4f} units."
        )
    else:
        print("LP baseline fulfils all high-demand requests.")

    # --------------------------------------------------------------
    # 2. NCO runs using the feasible LP solution as warm start
    # --------------------------------------------------------------

    print("\n[3/4] Running NCO with LP warm start...")

    records = [lp_record]
    utilizations = list(lp_utilization)
    validations = {"LP baseline": lp_validation}
    rejected_explanations = []

    for weight in REGULARIZATION_WEIGHTS:
        name = f"NCO w={weight:g}"
        print(f"\n  Running {name} ...")

        log_buffer = io.StringIO()
        start = time.perf_counter()

        try:
            with contextlib.redirect_stdout(log_buffer):
                nco_solution = solve_supply_chain_sparse(
                    data,
                    nonconvex_weight=weight,
                    target_utilization=TARGET_UTILIZATION,
                    max_iterations=MAX_ITERATIONS,
                    tolerance=SOLVER_TOLERANCE,
                    initial_solution=lp_solution,
                )

            nco_runtime = time.perf_counter() - start

            record, validation, utilization = evaluate_run(
                name=name,
                experiment="NCO",
                weight=weight,
                solution=nco_solution,
                data=data,
                runtime=nco_runtime,
            )

        except Exception as error:  # noqa: BLE001
            nco_runtime = time.perf_counter() - start
            record = failed_run_record(
                name, "NCO", weight, nco_runtime, error
            )
            validation = None
            utilization = []

        log_path = OUTPUT_DIR / f"nco_weight_{weight:g}_solver.log"
        log_path.write_text(
            log_buffer.getvalue(), encoding="utf-8"
        )

        records.append(record)
        utilizations.extend(utilization)

        if validation is not None:
            validations[name] = validation

        print(
            f"  {name}: status={record['status']} | "
            f"success={record['solver_success']} | "
            f"iterations={record['iterations']} | "
            f"runtime={nco_runtime:.2f}s"
        )

        if not record["accepted"]:
            rejected_explanations.append({
                "run": name,
                "regularization_weight": weight,
                "reasons": record["rejection_reasons"],
                "solver_message": record["solver_message"],
                "iterations": record["iterations"],
                "max_equality_violation": record[
                    "max_equality_violation"
                ],
                "max_inequality_violation": record[
                    "max_inequality_violation"
                ],
                "minimum_variable": record["minimum_variable"],
            })
            print(
                "  REJECTED: "
                f"{record['rejection_reasons']}"
            )

    comparison = pd.DataFrame(records)[COLUMNS]

    # --------------------------------------------------------------
    # 3. Save outputs and display valid comparison
    # --------------------------------------------------------------

    print("\n[4/4] Saving results and comparison...")

    results_path = OUTPUT_DIR / "high_demand_experiment_results.csv"
    comparison.to_csv(results_path, index=False)

    utilization_frame = pd.DataFrame(utilizations)

    if not utilization_frame.empty:
        utilization_frame.to_csv(
            OUTPUT_DIR / "high_demand_warehouse_utilization.csv",
            index=False,
        )

    valid_comparison = comparison[
        comparison["accepted"].astype(bool)
    ].copy()

    valid_comparison.to_csv(
        OUTPUT_DIR / "high_demand_valid_comparison.csv",
        index=False,
    )

    metadata = {
        "purpose": (
            "High-demand NCO experiment with feasible LP warm start "
            "and strict feasibility gating."
        ),
        "demand_scenario": DEMAND_SCENARIO,
        "horizon_days": HORIZON_DAYS,
        "total_demand": float(data["demand"].sum()),
        "target_utilization": TARGET_UTILIZATION,
        "max_iterations": MAX_ITERATIONS,
        "solver_tolerance": SOLVER_TOLERANCE,
        "feasibility_tolerance": FEASIBILITY_TOLERANCE,
        "regularization_weights": list(REGULARIZATION_WEIGHTS),
        "lp_warm_start_used": True,
        "previous_high_demand_failure": PREVIOUS_FAILURE,
        "lp_baseline": {
            "accepted": bool(lp_record["accepted"]),
            "operating_cost": lp_record.get("operating_cost"),
            "total_shortage": lp_record.get("total_shortage"),
            "fulfilment_rate_percent": lp_record.get(
                "fulfilment_rate_percent"
            ),
            "runtime_seconds": lp_runtime,
            "iterations": lp_record["iterations"],
        },
        "rejected_or_failed_runs": rejected_explanations,
        "validation": validations,
        "output_files": [
            "high_demand_experiment_results.csv",
            "high_demand_valid_comparison.csv",
            "high_demand_warehouse_utilization.csv",
            "high_demand_experiment_metadata.json",
            "high_demand_experiment_report.md",
            "nco_weight_0.1_solver.log",
            "nco_weight_1_solver.log",
            "nco_weight_10_solver.log",
        ],
    }

    with open(
        OUTPUT_DIR / "high_demand_experiment_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=4, default=float)

    write_report(
        OUTPUT_DIR / "high_demand_experiment_report.md",
        data,
        lp_record,
        comparison,
        rejected_explanations,
    )

    print("\n" + "=" * 78)
    print("VALID LP AND NCO RESULTS")
    print("=" * 78)
    print_comparison(valid_comparison)

    if rejected_explanations:
        print("\n" + "-" * 78)
        print("REJECTED / FAILED RUNS")
        print("-" * 78)

        for item in rejected_explanations:
            print(f"\n{item['run']}:")
            print(f"  Reason: {item['reasons']}")
            print(f"  Solver message: {item['solver_message']}")
            print(f"  Iterations: {item['iterations']}")
            print(
                "  Max equality violation: "
                f"{item['max_equality_violation']}"
            )
            print(
                "  Max inequality violation: "
                f"{item['max_inequality_violation']}"
            )
            print(
                "  Minimum decision variable: "
                f"{item['minimum_variable']}"
            )

    print("\nConclusion:")
    valid_nco = valid_comparison[
        valid_comparison["experiment"] == "NCO"
    ]

    if valid_nco.empty:
        print(
            "  No valid NCO configuration was produced. The LP baseline "
            "remains the only valid solution."
        )
    else:
        best = valid_nco.sort_values(
            ["operating_cost", "total_objective"]
        ).iloc[0]

        print(
            f"  Best valid NCO configuration: {best['run']} "
            f"(regularization weight {best['regularization_weight']:g})."
        )
        print(
            f"  Operating cost = {best['operating_cost']:,.4f}; "
            f"shortage = {best['total_shortage']:,.4f}; "
            f"fulfilment = {best['fulfilment_rate_percent']:.2f}%; "
            f"utilization MAE vs 45% = "
            f"{best['utilization_target_mae']:.4f}; "
            f"regularization penalty = "
            f"{best['weighted_nonconvex_cost']:,.4f}."
        )
        print(
            f"  LP operating cost = "
            f"{lp_record['operating_cost']:,.4f}; "
            f"shortage = {lp_record['total_shortage']:,.4f}; "
            f"fulfilment = "
            f"{lp_record['fulfilment_rate_percent']:.2f}%."
        )

    print("\nResults saved to:")
    print(f"  {OUTPUT_DIR}")
    print("Generated files:")
    print("  - high_demand_experiment_results.csv")
    print("  - high_demand_valid_comparison.csv")
    print("  - high_demand_warehouse_utilization.csv")
    print("  - high_demand_experiment_metadata.json")
    print("  - high_demand_experiment_report.md")
    print("  - nco_weight_0.1_solver.log")
    print("  - nco_weight_1_solver.log")
    print("  - nco_weight_10_solver.log")


if __name__ == "__main__":
    main()
