"""Shared helpers for the multi-weight quartic study and dashboard.

The module contains the experiment constants, the independent first-order
optimality residual used for solver validation, and pure data-loading and
filtering helpers.  It deliberately avoids importing Streamlit or running any
optimization so the dashboard and tests can reuse it safely.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIOS = ("low", "expected", "high")
INITIALIZATIONS = ("lp_warm_start", "greedy_feasible")
INITIALIZATION_LABELS = {
    "lp_warm_start": "LP warm start",
    "greedy_feasible": "Greedy feasible start",
}

TARGET_UTILIZATION = 0.45
FEASIBILITY_TOLERANCE = 1e-6
OPTIMALITY_TOLERANCE = 1e-4
ACTIVE_SET_TOLERANCE = 1e-3
SOLVER_GTOL = 1e-6
MAX_ITERATIONS = 1000
HORIZON_DAYS = 8

# The quartic penalty is O(1) when the weight is 1, while operating cost is
# O(10**2) to O(10**4) in the three demand scenarios.  A decade grid from 1 to
# 100,000 therefore spans "regularizer negligible" to "regularizer dominant"
# without arbitrary gaps.
WEIGHT_GRID = (1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)
WEIGHT_GRID_RATIONALE = (
    "At weight 1 the summed quartic penalty is O(1), which is below 0.1% of "
    "the 833-14,866 operating-cost range, so the regularizer is negligible. "
    "At weight 100,000 it is large enough to dominate operating cost. The "
    "decade grid 1, 10, 100, 1,000, 10,000, 100,000 spans this transition."
)

QUARTIC_ALL_RUNS_COLUMNS = [
    "scenario",
    "quartic_weight",
    "initialization",
    "initialization_label",
    "init_feasible",
    "init_total_objective",
    "solver_success",
    "solver_status",
    "solver_message",
    "iterations",
    "runtime_seconds",
    "operating_cost",
    "total_objective",
    "regularization_penalty",
    "fulfilment_rate_percent",
    "mean_warehouse_utilization",
    "mean_cross_warehouse_variance",
    "max_cross_warehouse_variance",
    "utilization_target_mae",
    "max_target_deviation",
    "feasible",
    "converged",
    "accepted",
    "max_equality_violation",
    "max_inequality_violation",
    "max_inventory_balance_error",
    "max_demand_balance_error",
    "max_warehouse_capacity_violation",
    "max_supplier_capacity_violation",
    "minimum_variable",
    "max_procurement_beyond_horizon",
    "solver_optimality",
    "first_order_optimality_residual",
    "optimality_threshold",
    "feasibility_tolerance",
    "total_demand",
    "total_shortage",
    "data_fingerprint",
    "notes",
    "rejection_reasons",
]

QUARTIC_SUMMARY_COLUMNS = [
    "scenario",
    "quartic_weight",
    "run_count",
    "feasible_count",
    "converged_count",
    "accepted_count",
    "best_initialization",
    "init_feasible",
    "operating_cost",
    "total_objective",
    "regularization_penalty",
    "fulfilment_rate_percent",
    "mean_warehouse_utilization",
    "mean_cross_warehouse_variance",
    "utilization_target_mae",
    "max_target_deviation",
    "solver_status",
    "first_order_optimality_residual",
    "runtime_seconds",
]

SOLVER_DIAGNOSTICS_COLUMNS = [
    "scenario",
    "quartic_weight",
    "initialization",
    "solver_success",
    "solver_status",
    "solver_message",
    "iterations",
    "runtime_seconds",
    "solver_optimality",
    "first_order_optimality_residual",
    "optimality_threshold",
    "feasible",
    "converged",
    "accepted",
    "rejection_reasons",
    "max_equality_violation",
    "max_inequality_violation",
    "minimum_variable",
]

THREE_MODEL_COMPARISON_COLUMNS = [
    "scenario",
    "model",
    "selection",
    "quartic_weight",
    "initialization",
    "lambda_value",
    "operating_cost",
    "fulfilment_rate_percent",
    "mean_warehouse_utilization",
    "mean_cross_warehouse_variance",
    "utilization_target_mae",
    "max_target_deviation",
    "feasible",
    "converged",
    "solver_status",
    "first_order_optimality_residual",
    "runtime_seconds",
]


def build_weight_grid():
    """Return the documented quartic weight grid."""

    return tuple(float(value) for value in WEIGHT_GRID)


def validate_weight_grid(weights):
    """Validate a candidate weight grid and return it as a tuple."""

    values = tuple(float(value) for value in weights)

    if not values:
        raise ValueError("The quartic weight grid must not be empty")

    if any(not np.isfinite(value) or value <= 0 for value in values):
        raise ValueError("Every quartic weight must be finite and positive")

    if list(values) != sorted(values):
        raise ValueError("The quartic weight grid must be increasing")

    if len(set(values)) != len(values):
        raise ValueError("The quartic weight grid must not contain duplicates")

    return values


def compute_free_variable_indices(data):
    """Return the optimizer's free-variable indices and tensor shapes.

    This mirrors the fixed late-procurement mask used by the production
    sparse solver so the optimality check is evaluated on the same decision
    vector as the solver.
    """

    S = len(data["suppliers"])
    W = len(data["warehouses"])
    P = len(data["products"])
    R = len(data["stores"])
    T = len(data["dates"])

    shapes = [
        (S, W, P, T),
        (W, R, P, T),
        (W, P, T),
        (R, P, T),
    ]
    sizes = [int(np.prod(shape)) for shape in shapes]
    total_variables = sum(sizes)

    fixed_mask = np.zeros(total_variables, dtype=bool)

    for s in range(S):
        lead = int(data["lead_times"][s])

        for w in range(W):
            for p in range(P):
                for t in range(T):
                    if t + lead >= T:
                        index = ((s * W + w) * P + p) * T + t
                        fixed_mask[index] = True

    return np.flatnonzero(~fixed_mask), shapes, sizes


def first_order_optimality_residual(
    solution,
    data,
    gradient_function,
    gradient_kwargs=None,
    active_tolerance=ACTIVE_SET_TOLERANCE,
):
    """Compute an independent KKT stationarity residual.

    The gradient is projected onto the null space of the active constraint
    Jacobian (equalities, inequalities that are active at the solution, and
    variables at their zero lower bound).  The returned value is the infinity
    norm of the remaining gradient component.  This is a necessary first-order
    condition, not a proof of global optimality.
    """

    from scipy.sparse import coo_matrix, vstack
    from scipy.sparse.linalg import lsqr

    from supply_chain_optimizer.optimization.sparse_solver import (
        build_sparse_constraints,
    )

    gradient_kwargs = dict(gradient_kwargs or {})

    procurement = np.asarray(solution["procurement"], dtype=float)
    shipments = np.asarray(solution["shipments"], dtype=float)
    inventory = np.asarray(solution["inventory"], dtype=float)
    shortage = np.asarray(solution["shortage"], dtype=float)

    gradients = gradient_function(
        procurement,
        shipments,
        inventory,
        shortage,
        data,
        **gradient_kwargs,
    )

    full_gradient = np.concatenate([
        gradients[0].ravel(),
        gradients[1].ravel(),
        gradients[2].ravel(),
        gradients[3].ravel(),
    ])

    free_indices, shapes, sizes = compute_free_variable_indices(data)

    full_variables = np.concatenate([
        procurement.ravel(),
        shipments.ravel(),
        inventory.ravel(),
        shortage.ravel(),
    ])

    z = full_variables[free_indices]
    gradient = full_gradient[free_indices]

    A_eq, b_eq, A_ineq, b_ineq = build_sparse_constraints(
        data, shapes, sizes, free_indices
    )

    equality_residual = A_eq @ z - b_eq
    inequality_residual = A_ineq @ z - b_ineq

    active_inequality = inequality_residual >= -active_tolerance
    active_bound = z <= active_tolerance

    rows = [A_eq]

    if np.any(active_inequality):
        rows.append(A_ineq[active_inequality])

    if np.any(active_bound):
        bound_indices = np.flatnonzero(active_bound)
        bound_rows = coo_matrix(
            (
                np.ones(bound_indices.size),
                (np.arange(bound_indices.size), bound_indices),
            ),
            shape=(bound_indices.size, z.size),
        )
        rows.append(bound_rows.tocsr())

    active_jacobian = vstack(rows, format="csc")

    if active_jacobian.shape[0] == 0:
        return float(np.max(np.abs(gradient)))

    solution_vector = lsqr(
        active_jacobian.T,
        gradient,
        atol=1e-10,
        btol=1e-10,
        iter_lim=2000,
    )[0]

    residual = gradient - active_jacobian.T @ solution_vector

    return float(np.max(np.abs(residual)))


def _bool_series(frame, column):
    if column not in frame:
        return pd.Series(False, index=frame.index)
    return frame[column].fillna(False).astype(bool)


def summarize_quartic_runs(all_runs):
    """Aggregate quartic runs into one row per scenario and weight.

    The reported metrics come from the best accepted run (feasible and
    converged) by total objective.  If no run is accepted, the best feasible
    run is used, and if no run is feasible the first run is used.  Counts of
    feasible, converged and accepted runs are always reported separately.
    """

    if all_runs is None or len(all_runs) == 0:
        return pd.DataFrame(columns=QUARTIC_SUMMARY_COLUMNS)

    frame = all_runs.copy()
    frame["feasible"] = _bool_series(frame, "feasible")
    frame["converged"] = _bool_series(frame, "converged")
    frame["accepted"] = _bool_series(frame, "accepted")

    rows = []

    for (scenario, weight), group in frame.groupby(
        ["scenario", "quartic_weight"], sort=False
    ):
        accepted = group[group["accepted"]]
        feasible = group[group["feasible"]]

        if len(accepted):
            best = accepted.sort_values(
                "total_objective", na_position="last"
            ).iloc[0]
        elif len(feasible):
            best = feasible.sort_values(
                "total_objective", na_position="last"
            ).iloc[0]
        else:
            best = group.sort_values(
                "first_order_optimality_residual", na_position="last"
            ).iloc[0]

        rows.append({
            "scenario": scenario,
            "quartic_weight": float(weight),
            "run_count": int(len(group)),
            "feasible_count": int(group["feasible"].sum()),
            "converged_count": int(group["converged"].sum()),
            "accepted_count": int(group["accepted"].sum()),
            "best_initialization": str(best.get("initialization", "")),
            "init_feasible": bool(best.get("init_feasible", False)),
            "operating_cost": best.get("operating_cost", np.nan),
            "total_objective": best.get("total_objective", np.nan),
            "regularization_penalty": best.get(
                "regularization_penalty", np.nan
            ),
            "fulfilment_rate_percent": best.get(
                "fulfilment_rate_percent", np.nan
            ),
            "mean_warehouse_utilization": best.get(
                "mean_warehouse_utilization", np.nan
            ),
            "mean_cross_warehouse_variance": best.get(
                "mean_cross_warehouse_variance", np.nan
            ),
            "utilization_target_mae": best.get(
                "utilization_target_mae", np.nan
            ),
            "max_target_deviation": best.get(
                "max_target_deviation", np.nan
            ),
            "solver_status": best.get("solver_status", ""),
            "first_order_optimality_residual": best.get(
                "first_order_optimality_residual", np.nan
            ),
            "runtime_seconds": best.get("runtime_seconds", np.nan),
        })

    summary = pd.DataFrame(rows, columns=QUARTIC_SUMMARY_COLUMNS)

    scenario_order = {
        scenario: index for index, scenario in enumerate(SCENARIOS)
    }

    summary["_scenario_order"] = summary["scenario"].map(scenario_order)
    summary = summary.sort_values(
        ["_scenario_order", "quartic_weight"]
    ).drop(columns="_scenario_order")

    return summary.reset_index(drop=True)


def load_quartic_study(output_dir):
    """Load the quartic study artifacts and validate their schemas.

    Missing files are returned as ``None`` so the dashboard can show a clear
    warning instead of failing to start.  Files that exist but lack required
    columns raise ``ValueError``.
    """

    output_dir = Path(output_dir)

    result = {
        "all_runs": None,
        "summary": None,
        "solver_diagnostics": None,
        "three_model_comparison": None,
        "metadata": None,
    }

    csv_files = {
        "all_runs": ("quartic_all_runs.csv", QUARTIC_ALL_RUNS_COLUMNS),
        "summary": ("quartic_summary.csv", QUARTIC_SUMMARY_COLUMNS),
        "solver_diagnostics": (
            "solver_diagnostics.csv",
            SOLVER_DIAGNOSTICS_COLUMNS,
        ),
        "three_model_comparison": (
            "three_model_comparison.csv",
            THREE_MODEL_COMPARISON_COLUMNS,
        ),
    }

    for key, (filename, required_columns) in csv_files.items():
        path = output_dir / filename

        if not path.exists():
            continue

        frame = pd.read_csv(path)
        missing = [
            column for column in required_columns
            if column not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"{filename} is missing required columns: {missing}"
            )

        result[key] = frame

    metadata_path = output_dir / "experiment_metadata.json"

    if metadata_path.exists():
        result["metadata"] = json.loads(
            metadata_path.read_text(encoding="utf-8")
        )

    return result


def filter_quartic_runs(
    all_runs,
    scenario=None,
    weight=None,
    initialization=None,
):
    """Filter quartic runs by scenario, weight and initialization."""

    if all_runs is None:
        return None

    filtered = all_runs

    if scenario is not None:
        filtered = filtered[filtered["scenario"] == scenario]

    if weight is not None:
        filtered = filtered[
            np.isclose(
                filtered["quartic_weight"].astype(float),
                float(weight),
            )
        ]

    if initialization is not None:
        filtered = filtered[
            filtered["initialization"] == initialization
        ]

    return filtered.copy()


def available_weights(all_runs, scenario=None):
    """Return the sorted weights present in the run table."""

    if all_runs is None or len(all_runs) == 0:
        return []

    frame = all_runs

    if scenario is not None:
        frame = frame[frame["scenario"] == scenario]

    return sorted(
        float(value)
        for value in frame["quartic_weight"].dropna().unique()
    )
