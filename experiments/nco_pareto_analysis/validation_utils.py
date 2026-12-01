"""Validation, metric and formatting helpers for the Pareto experiment."""

import hashlib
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
GRADIENT_TOLERANCE = 1e-4


RESULTS_COLUMNS = [
    "scenario",
    "run",
    "method",
    "lambda_value",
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
    "operating_cost_increase_pct",
    "procurement_cost",
    "inbound_transport_cost",
    "outbound_transport_cost",
    "holding_cost",
    "shortage_cost",
    "objective_value",
    "regularization_penalty",
    "mean_warehouse_utilization",
    "utilization_target_mae",
    "mean_absolute_cross_warehouse_deviation",
    "max_warehouse_utilization_deviation",
    "mean_cross_warehouse_variance",
    "max_cross_warehouse_variance",
    "variance_reduction_pct",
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


def fingerprint_data(data):
    """Hash every input shared by LP and NCO within a scenario."""

    digest = hashlib.sha256()

    keys = (
        "demand",
        "initial_inventory",
        "lead_times",
        "warehouse_capacities",
        "supplier_daily_capacity",
        "procurement_cost",
        "inbound_cost",
        "outbound_cost",
        "holding_cost",
        "shortage_penalty",
        "dates",
    )

    for key in keys:
        values = np.asarray(data[key])
        digest.update(str(key).encode("utf-8"))
        digest.update(str(values.shape).encode("utf-8"))
        digest.update(str(values.dtype).encode("utf-8"))
        digest.update(np.ascontiguousarray(values).tobytes())

    return digest.hexdigest()


def utilization_matrix(solution, data):
    """Warehouse-by-day utilization matrix."""

    inventory = np.asarray(solution["inventory"], dtype=float)
    capacities = np.asarray(data["warehouse_capacities"], dtype=float)

    return inventory.sum(axis=1) / capacities[:, None]


def validate_solution(solution, data):
    """Independently recompute every constraint residual."""

    procurement = np.asarray(solution["procurement"], dtype=float)
    shipments = np.asarray(solution["shipments"], dtype=float)
    inventory = np.asarray(solution["inventory"], dtype=float)
    shortage = np.asarray(solution["shortage"], dtype=float)

    arrays = (procurement, shipments, inventory, shortage)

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

    minimum_variable = float(min(np.min(array) for array in arrays))

    max_inventory_balance_error = float(
        np.max(np.abs(inventory_residual))
    )
    max_demand_balance_error = float(np.max(np.abs(demand_residual)))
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
        "total_demand": float(np.sum(data["demand"])),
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


def rejection_reasons(result, validation, sparse_feasible=None):
    """Return every reason a solution is not accepted."""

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
            "procurement beyond horizon: "
            f"{validation['max_procurement_beyond_horizon']:.6g}"
        )

    if sparse_feasible is False:
        reasons.append("solver marked the solution infeasible")

    if not reasons:
        reasons.append("unknown validation failure")

    return reasons


def evaluate_solution(
    scenario,
    name,
    method,
    lambda_value,
    solution,
    data,
    runtime,
    require_solver_feasible,
):
    """Accept/reject a run and compute all requested metrics."""

    result = solution["result"]
    validation = validate_solution(solution, data)

    solver_feasible = (
        bool(solution.get("feasible"))
        if require_solver_feasible
        else None
    )

    accepted = bool(result.success) and validation["overall_pass"]

    if require_solver_feasible and solver_feasible is not True:
        accepted = False

    reasons = []

    if not accepted:
        reasons = rejection_reasons(
            result, validation, sparse_feasible=solver_feasible
        )

    record = {column: np.nan for column in RESULTS_COLUMNS}

    record.update({
        "scenario": scenario,
        "run": name,
        "method": method,
        "lambda_value": float(lambda_value),
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "rejection_reasons": " | ".join(reasons) if reasons else "",
        "solver_success": bool(result.success),
        "solver_message": str(result.message),
        "iterations": int(getattr(result, "nit", 0) or 0),
        "runtime_seconds": float(runtime),
        "total_demand": validation["total_demand"],
        "minimum_variable": validation["minimum_variable"],
        "max_equality_violation": validation["max_equality_violation"],
        "max_inequality_violation": validation[
            "max_inequality_violation"
        ],
        "max_inventory_balance_error": validation[
            "max_inventory_balance_error"
        ],
        "max_demand_balance_error": validation[
            "max_demand_balance_error"
        ],
        "max_warehouse_capacity_violation": validation[
            "max_warehouse_capacity_violation"
        ],
        "max_supplier_capacity_violation": validation[
            "max_supplier_capacity_violation"
        ],
        "max_procurement_beyond_horizon": validation[
            "max_procurement_beyond_horizon"
        ],
        "sparse_solver_feasible": solver_feasible,
        "checks": json.dumps(validation["checks"], sort_keys=True),
    })

    utilization_summary = []
    utilization_daily = []

    if accepted:
        components = solution["objective_components"]

        operating_cost = float(
            components["procurement_cost"]
            + components["inbound_transport_cost"]
            + components["outbound_transport_cost"]
            + components["holding_cost"]
            + components["shortage_cost"]
        )

        shortage = np.asarray(solution["shortage"], dtype=float)
        total_shortage = float(np.sum(np.maximum(shortage, 0.0)))
        fulfilled = validation["total_demand"] - total_shortage
        fulfilment = (
            fulfilled / validation["total_demand"] * 100.0
            if validation["total_demand"] > 0
            else 0.0
        )

        utilization = utilization_matrix(solution, data)
        daily_variance = np.var(utilization, axis=0, ddof=0)
        daily_mean = np.mean(utilization, axis=0, keepdims=True)

        record.update({
            "fulfilled_demand": float(fulfilled),
            "total_shortage": total_shortage,
            "fulfilment_rate_percent": float(fulfilment),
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
            "objective_value": float(components["total_cost"]),
            "regularization_penalty": float(
                components.get(
                    "weighted_utilization_variance", 0.0
                )
            ),
            "mean_warehouse_utilization": float(np.mean(utilization)),
            "utilization_target_mae": float(
                np.mean(np.abs(utilization - TARGET_UTILIZATION))
            ),
            "mean_absolute_cross_warehouse_deviation": float(
                np.mean(np.abs(utilization - daily_mean))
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

        for index, warehouse in enumerate(data["warehouses"]):
            values = utilization[index]

            utilization_summary.append({
                "scenario": scenario,
                "run": name,
                "method": method,
                "lambda_value": float(lambda_value),
                "warehouse": warehouse,
                "mean_utilization": float(np.mean(values)),
                "min_utilization": float(np.min(values)),
                "max_utilization": float(np.max(values)),
                "target_utilization": TARGET_UTILIZATION,
                "mean_absolute_target_deviation": float(
                    np.mean(np.abs(values - TARGET_UTILIZATION))
                ),
                "mean_absolute_cross_warehouse_deviation": float(
                    np.mean(np.abs(values - daily_mean[0]))
                ),
            })

            for day_index, value in enumerate(values):
                utilization_daily.append({
                    "scenario": scenario,
                    "run": name,
                    "method": method,
                    "lambda_value": float(lambda_value),
                    "warehouse": warehouse,
                    "day": day_index + 1,
                    "date": str(data["dates"][day_index]),
                    "utilization": float(value),
                })

    return (
        record,
        validation,
        utilization_summary,
        utilization_daily,
    )


def failed_record(scenario, name, method, lambda_value, error):
    """Record an exception without inventing objective values."""

    record = {column: np.nan for column in RESULTS_COLUMNS}

    record.update({
        "scenario": scenario,
        "run": name,
        "method": method,
        "lambda_value": float(lambda_value),
        "status": "failed",
        "accepted": False,
        "rejection_reasons": f"{type(error).__name__}: {error}",
        "solver_success": False,
        "solver_message": str(error),
    })

    return record


def add_relative_metrics(frame, lp_record):
    """Add cost-increase and variance-reduction columns versus LP."""

    frame = frame.copy()

    lp_operating = float(lp_record["operating_cost"])
    lp_variance = float(lp_record["mean_cross_warehouse_variance"])
    lp_mae = float(lp_record["utilization_target_mae"])
    lp_shortage = float(lp_record["total_shortage"])

    valid = frame["accepted"].astype(bool) & frame["operating_cost"].notna()

    frame["operating_cost_increase_pct"] = np.nan
    frame["variance_reduction_pct"] = np.nan
    frame["utilization_mae_change_pct"] = np.nan
    frame["shortage_change"] = np.nan

    frame.loc[valid, "operating_cost_increase_pct"] = (
        (frame.loc[valid, "operating_cost"] - lp_operating)
        / lp_operating * 100.0
    )
    frame.loc[valid, "variance_reduction_pct"] = (
        (lp_variance - frame.loc[valid, "mean_cross_warehouse_variance"])
        / lp_variance * 100.0
    )
    frame.loc[valid, "utilization_mae_change_pct"] = (
        (frame.loc[valid, "utilization_target_mae"] - lp_mae)
        / lp_mae * 100.0
    )
    frame.loc[valid, "shortage_change"] = (
        frame.loc[valid, "total_shortage"] - lp_shortage
    )

    return frame


def finite_difference_gradient_check(
    data,
    objective_function,
    gradient_function,
    weight,
    base_solution,
    samples_per_array=5,
    epsilon=1e-6,
    seed=0,
    perturb=0.01,
):
    """Compare analytical gradients with central finite differences.

    Checks at the LP solution and at a uniformly perturbed point so the test
    is not restricted to the warm-start point.
    """

    rng = np.random.default_rng(seed)

    base_arrays = {
        "procurement": np.asarray(
            base_solution["procurement"], dtype=float
        ).copy(),
        "shipments": np.asarray(
            base_solution["shipments"], dtype=float
        ).copy(),
        "inventory": np.asarray(
            base_solution["inventory"], dtype=float
        ).copy(),
        "shortage": np.asarray(
            base_solution["shortage"], dtype=float
        ).copy(),
    }

    index_map = {
        "procurement": 0,
        "shipments": 1,
        "inventory": 2,
        "shortage": 3,
    }

    points = {
        "lp_solution": {
            name: array.copy() for name, array in base_arrays.items()
        },
        "perturbed": {
            name: array + perturb
            for name, array in base_arrays.items()
        },
    }

    max_relative_error = 0.0
    checks = 0

    for point_arrays in points.values():
        q = point_arrays["procurement"]
        x = point_arrays["shipments"]
        inv = point_arrays["inventory"]
        u = point_arrays["shortage"]

        analytical = gradient_function(
            q, x, inv, u, data, balance_weight=weight
        )

        for name, array in point_arrays.items():
            gradient = analytical[index_map[name]]

            for _ in range(samples_per_array):
                index = tuple(
                    int(rng.integers(0, dim)) for dim in array.shape
                )
                original = float(array[index])

                array[index] = original + epsilon
                plus = objective_function(
                    q, x, inv, u, data, balance_weight=weight
                )["total_cost"]

                array[index] = original - epsilon
                minus = objective_function(
                    q, x, inv, u, data, balance_weight=weight
                )["total_cost"]

                array[index] = original

                finite_difference = (plus - minus) / (2.0 * epsilon)
                analytical_value = float(gradient[index])

                relative_error = abs(
                    finite_difference - analytical_value
                ) / max(
                    1.0,
                    abs(finite_difference),
                    abs(analytical_value),
                )

                max_relative_error = max(
                    max_relative_error, float(relative_error)
                )
                checks += 1

    return {
        "checks": checks,
        "points_checked": list(points),
        "max_relative_error": float(max_relative_error),
        "passed": bool(max_relative_error <= GRADIENT_TOLERANCE),
        "tolerance": GRADIENT_TOLERANCE,
    }


def markdown_table(headers, rows):
    """Build a Markdown table without optional dependencies."""

    header_line = "| " + " | ".join(headers) + " |"
    separator = "|" + "|".join(["---"] * len(headers)) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]

    return "\n".join([header_line, separator] + body)


def format_lambda(value):
    """Readable lambda label."""

    return f"{float(value):,.0f}"
