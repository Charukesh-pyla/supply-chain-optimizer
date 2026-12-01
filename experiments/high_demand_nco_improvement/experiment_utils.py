"""Shared validation and reporting helpers for the NCO improvement study."""

import json

import numpy as np
import pandas as pd

from supply_chain_optimizer.optimization.constraints import (
    calculate_demand_balance,
    calculate_inventory_balance,
    calculate_supplier_capacity_residual,
    calculate_warehouse_capacity_residual,
)


TARGET_UTILIZATION = 0.45
FEASIBILITY_TOLERANCE = 1e-6


RESULTS_COLUMNS = [
    "run",
    "experiment_family",
    "regularizer_type",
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
    "regularizer_value",
    "regularizer_weighted",
    "total_objective",
    "mean_warehouse_utilization",
    "utilization_target_mae",
    "max_warehouse_utilization_deviation",
    "mean_cross_warehouse_variance",
    "max_cross_warehouse_variance",
    "minimum_variable",
    "max_equality_violation",
    "max_inequality_violation",
    "max_inventory_balance_error",
    "max_demand_balance_error",
    "max_warehouse_capacity_violation",
    "max_supplier_capacity_violation",
    "max_procurement_beyond_horizon",
    "sparse_solver_feasible",
    "checks",
]


def validate_solution(solution, data):
    """Independently validate all constraints and feasibility diagnostics."""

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
    """Explain why a run is not accepted."""

    reasons = []

    if not bool(result.success):
        reasons.append(f"solver did not converge: {result.message}")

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
        reasons.append("sparse solver marked the solution infeasible")

    if not reasons:
        reasons.append("unknown validation failure")

    return reasons


def evaluate_solution(
    name,
    experiment_family,
    regularizer_type,
    weight,
    solution,
    data,
    runtime,
    regularizer_key,
    weighted_regularizer_key,
    require_sparse_feasible,
):
    """Build a validated result record and per-warehouse utilization rows."""

    result = solution["result"]
    validation = validate_solution(solution, data)

    sparse_feasible = (
        bool(solution.get("feasible"))
        if require_sparse_feasible
        else None
    )

    accepted = bool(result.success) and validation["overall_pass"]

    if require_sparse_feasible and sparse_feasible is not True:
        accepted = False

    reasons = []
    if not accepted:
        reasons = build_rejection_reasons(
            result,
            validation,
            sparse_feasible=sparse_feasible,
        )

    record = {column: np.nan for column in RESULTS_COLUMNS}
    record.update({
        "run": name,
        "experiment_family": experiment_family,
        "regularizer_type": regularizer_type,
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
        "checks": json.dumps(validation["checks"], sort_keys=True),
    })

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
        utilization = inventory.sum(axis=1) / capacities[:, None]
        daily_variance = np.var(utilization, axis=0, ddof=0)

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
            "regularizer_value": components[regularizer_key],
            "regularizer_weighted": components[
                weighted_regularizer_key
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
            "mean_cross_warehouse_variance": float(
                np.mean(daily_variance)
            ),
            "max_cross_warehouse_variance": float(
                np.max(daily_variance)
            ),
        })

    utilization_rows = []

    if accepted:
        inventory = np.asarray(solution["inventory"], dtype=float)
        capacities = np.asarray(
            data["warehouse_capacities"], dtype=float
        )
        utilization = inventory.sum(axis=1) / capacities[:, None]

        for index, warehouse in enumerate(data["warehouses"]):
            values = utilization[index]
            utilization_rows.append({
                "run": name,
                "experiment_family": experiment_family,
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

    return record, validation, utilization_rows


def failed_record(name, experiment_family, regularizer_type, weight, runtime, error):
    """Record an exception without inventing objective values."""

    record = {column: np.nan for column in RESULTS_COLUMNS}
    record.update({
        "run": name,
        "experiment_family": experiment_family,
        "regularizer_type": regularizer_type,
        "regularization_weight": weight,
        "status": "failed",
        "accepted": False,
        "rejection_reasons": f"{type(error).__name__}: {error}",
        "solver_success": False,
        "solver_message": str(error),
        "runtime_seconds": float(runtime),
    })
    return record


def markdown_table(headers, rows):
    """Build a Markdown table without optional dependencies."""

    header_line = "| " + " | ".join(headers) + " |"
    separator = "|" + "|".join(["---"] * len(headers)) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator] + body)


def comparison_table(frame):
    """Return formatted printable comparison rows."""

    rows = []

    for row in frame.itertuples():
        rows.append([
            row.run,
            row.regularizer_type,
            f"{row.regularization_weight:g}",
            f"{row.operating_cost:,.4f}",
            f"{row.total_shortage:,.6f}",
            f"{row.fulfilment_rate_percent:.4f}",
            f"{row.utilization_target_mae:.6f}",
            f"{row.regularizer_weighted:,.6f}",
            f"{row.runtime_seconds:.2f}",
            f"{row.iterations}",
        ])

    return markdown_table(
        [
            "Run",
            "Regularizer",
            "Weight",
            "Operating cost",
            "Shortage",
            "Fulfilment %",
            "Util. MAE vs 45%",
            "Reg. penalty",
            "Runtime (s)",
            "Iterations",
        ],
        rows,
    )
