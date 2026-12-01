#!/usr/bin/env python
"""Multi-weight quartic target-utilization study.

This script makes the quartic non-convex model the central NCO experiment.  It
solves the LP baseline, the convex variance benchmark (at the criterion-E
lambda from the existing 39-run study), and the quartic model over a documented
weight grid.  Every quartic run is repeated from two independently constructed
feasible starting points:

* the LP optimum, and
* a greedy feasible solution built from initial inventory with zero
  procurement.

For every run the script records the solver termination reason, an independent
feasibility check, and an independent first-order optimality residual.  Failed
and unconverged runs are preserved.  No global-optimality claim is made.

Run from the repository root:

    python experiments/quartic_study/run_quartic_study.py
"""

from __future__ import annotations

import contextlib
import io
import json
import sys
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nco_pareto_analysis"))

from supply_chain_optimizer.optimization.data import (  # noqa: E402
    DEMAND_SCENARIOS,
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)
from supply_chain_optimizer.optimization.objective import (  # noqa: E402
    calculate_objective,
    calculate_objective_gradient,
)
from supply_chain_optimizer.optimization.quartic import (  # noqa: E402
    nonconvex_interval_end,
)
from supply_chain_optimizer.optimization.quartic_study import (  # noqa: E402
    ACTIVE_SET_TOLERANCE,
    FEASIBILITY_TOLERANCE,
    HORIZON_DAYS,
    INITIALIZATION_LABELS,
    INITIALIZATIONS,
    MAX_ITERATIONS,
    OPTIMALITY_TOLERANCE,
    QUARTIC_ALL_RUNS_COLUMNS,
    QUARTIC_SUMMARY_COLUMNS,
    SCENARIOS,
    SOLVER_DIAGNOSTICS_COLUMNS,
    SOLVER_GTOL,
    TARGET_UTILIZATION,
    THREE_MODEL_COMPARISON_COLUMNS,
    WEIGHT_GRID,
    WEIGHT_GRID_RATIONALE,
    build_weight_grid,
    first_order_optimality_residual,
    summarize_quartic_runs,
    validate_weight_grid,
)
from supply_chain_optimizer.optimization.solver import (  # noqa: E402
    create_initial_solution,
)
from supply_chain_optimizer.optimization.sparse_solver import (  # noqa: E402
    solve_supply_chain_sparse,
)
from pareto_objective import (  # noqa: E402
    calculate_balance_gradient,
    calculate_balance_objective,
)
from pareto_solver import solve_pareto_nco  # noqa: E402
from validation_utils import (  # noqa: E402
    fingerprint_data,
    utilization_matrix,
    validate_solution,
)


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "quartic_study"
SOLVER_LOG_DIR = OUTPUT_DIR / "solver_logs"
AUTHORITATIVE_RESULTS = (
    PROJECT_ROOT
    / "experiments"
    / "nco_pareto_analysis"
    / "results"
    / "raw_results"
    / "raw_results.csv"
)
PARETO_METADATA = (
    PROJECT_ROOT
    / "experiments"
    / "nco_pareto_analysis"
    / "results"
    / "metadata.json"
)
SELECTED_SOLUTIONS = (
    PROJECT_ROOT
    / "artifacts"
    / "final_experiment_validation"
    / "selected_solutions_comparison.csv"
)


def run_with_timing(function, **kwargs):
    """Run a solver, capture its verbose output, and measure wall time."""

    buffer = io.StringIO()
    start = time.perf_counter()

    try:
        with contextlib.redirect_stdout(buffer):
            solution = function(**kwargs)
    except Exception as error:
        error.runtime_seconds = time.perf_counter() - start
        error.solver_log = buffer.getvalue()
        raise

    runtime = time.perf_counter() - start
    return solution, runtime, buffer.getvalue()


def load_selected_variance_lambdas():
    """Read criterion-E lambdas from the existing 39-run selection table."""

    selected = pd.read_csv(SELECTED_SOLUTIONS)
    criterion_e = selected[selected["selection_code"] == "E"]

    lambdas = {
        row.scenario: float(row.lambda_value)
        for row in criterion_e.itertuples()
    }

    missing = [scenario for scenario in SCENARIOS if scenario not in lambdas]

    if missing:
        raise RuntimeError(
            "Selection table is missing criterion E rows for: "
            f"{missing}"
        )

    return lambdas


def load_authoritative_results():
    """Load and sanity-check the existing 39-run results (read-only)."""

    frame = pd.read_csv(AUTHORITATIVE_RESULTS)

    expected_counts = {"LP": 3, "NCO": 36}
    counts = frame["method"].value_counts().to_dict()

    if counts != expected_counts:
        raise RuntimeError(
            "Unexpected 39-run result composition: "
            f"{counts} (expected {expected_counts})"
        )

    if len(frame) != 39:
        raise RuntimeError(
            f"Expected 39 authoritative rows, found {len(frame)}"
        )

    return frame


def verify_same_inputs(data_by_scenario, fingerprints):
    """Confirm the current inputs match the 39-run experiment fingerprints."""

    metadata = json.loads(PARETO_METADATA.read_text(encoding="utf-8"))
    checks = []

    for scenario in SCENARIOS:
        recorded = metadata["scenarios"][scenario]["fingerprint"]
        current = fingerprints[scenario]
        passed = recorded == current

        checks.append({
            "scenario": scenario,
            "recorded_fingerprint": recorded,
            "current_fingerprint": current,
            "match": passed,
        })

        if not passed:
            raise RuntimeError(
                f"Input fingerprint mismatch for {scenario}: "
                f"39-run={recorded}, current={current}"
            )

    recorded_total = {
        scenario: float(metadata["scenarios"][scenario]["total_demand"])
        for scenario in SCENARIOS
    }
    current_total = {
        scenario: float(np.sum(data_by_scenario[scenario]["demand"]))
        for scenario in SCENARIOS
    }

    for scenario in SCENARIOS:
        if not np.isclose(
            recorded_total[scenario],
            current_total[scenario],
            rtol=0.0,
            atol=1e-9,
        ):
            raise RuntimeError(
                f"Total demand mismatch for {scenario}: "
                f"39-run={recorded_total[scenario]}, "
                f"current={current_total[scenario]}"
            )

    return checks


def solution_metrics(solution, data):
    """Compute the shared metrics from a solved model."""

    validation = validate_solution(solution, data)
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
    total_demand = float(validation["total_demand"])
    fulfilled = total_demand - total_shortage
    fulfilment = (
        fulfilled / total_demand * 100.0 if total_demand > 0 else 0.0
    )

    utilization = utilization_matrix(solution, data)
    daily_variance = np.var(utilization, axis=0, ddof=0)
    target_deviation = np.abs(utilization - TARGET_UTILIZATION)

    return {
        "validation": validation,
        "components": components,
        "operating_cost": operating_cost,
        "total_shortage": total_shortage,
        "total_demand": total_demand,
        "fulfilment_rate_percent": float(fulfilment),
        "mean_warehouse_utilization": float(np.mean(utilization)),
        "mean_cross_warehouse_variance": float(np.mean(daily_variance)),
        "max_cross_warehouse_variance": float(np.max(daily_variance)),
        "utilization_target_mae": float(np.mean(target_deviation)),
        "max_target_deviation": float(np.max(target_deviation)),
        "utilization": utilization,
    }


def evaluate_base_model(
    scenario,
    model,
    solution,
    data,
    runtime,
    fingerprint,
    lambda_value=0.0,
):
    """Evaluate the LP or convex-variance benchmark."""

    metrics = solution_metrics(solution, data)
    result = solution["result"]

    if model == "LP":
        gradient_function = calculate_objective_gradient
        gradient_kwargs = {
            "nonconvex_weight": 0.0,
            "target_utilization": TARGET_UTILIZATION,
        }
        regularization_penalty = 0.0
    else:
        gradient_function = calculate_balance_gradient
        gradient_kwargs = {
            "balance_weight": float(lambda_value),
            "target_utilization": TARGET_UTILIZATION,
        }
        regularization_penalty = float(
            metrics["components"].get("weighted_utilization_variance", 0.0)
        )

    residual = first_order_optimality_residual(
        solution,
        data,
        gradient_function,
        gradient_kwargs,
    )

    solver_success = bool(result.success)
    feasible = bool(metrics["validation"]["overall_pass"])
    converged = bool(
        solver_success and residual <= OPTIMALITY_TOLERANCE
    )
    accepted = bool(feasible and converged)

    reasons = []

    if not solver_success:
        reasons.append(f"solver did not converge: {result.message}")

    if not feasible:
        reasons.append(
            "infeasible: "
            f"eq={metrics['validation']['max_equality_violation']:.3e}, "
            f"ineq={metrics['validation']['max_inequality_violation']:.3e}, "
            f"min={metrics['validation']['minimum_variable']:.3e}"
        )

    if not converged:
        reasons.append(
            f"first-order residual {residual:.3e} > "
            f"{OPTIMALITY_TOLERANCE:.1e}"
        )

    return {
        "scenario": scenario,
        "model": model,
        "lambda_value": float(lambda_value),
        "solver_success": solver_success,
        "solver_status": str(result.message),
        "iterations": int(getattr(result, "nit", 0) or 0),
        "runtime_seconds": float(runtime),
        "operating_cost": metrics["operating_cost"],
        "regularization_penalty": regularization_penalty,
        "total_objective": float(metrics["components"]["total_cost"]),
        "fulfilment_rate_percent": metrics["fulfilment_rate_percent"],
        "mean_warehouse_utilization": metrics[
            "mean_warehouse_utilization"
        ],
        "mean_cross_warehouse_variance": metrics[
            "mean_cross_warehouse_variance"
        ],
        "max_cross_warehouse_variance": metrics[
            "max_cross_warehouse_variance"
        ],
        "utilization_target_mae": metrics["utilization_target_mae"],
        "max_target_deviation": metrics["max_target_deviation"],
        "feasible": feasible,
        "converged": converged,
        "accepted": accepted,
        "max_equality_violation": float(
            metrics["validation"]["max_equality_violation"]
        ),
        "max_inequality_violation": float(
            metrics["validation"]["max_inequality_violation"]
        ),
        "minimum_variable": float(
            metrics["validation"]["minimum_variable"]
        ),
        "first_order_optimality_residual": float(residual),
        "data_fingerprint": fingerprint,
        "rejection_reasons": " | ".join(reasons),
        "utilization": metrics["utilization"],
    }


def evaluate_quartic_run(
    scenario,
    weight,
    initialization,
    init_feasible,
    init_objective,
    solution,
    data,
    runtime,
    fingerprint,
):
    """Evaluate one quartic solve, preserving all diagnostics."""

    metrics = solution_metrics(solution, data)
    result = solution["result"]

    residual = first_order_optimality_residual(
        solution,
        data,
        calculate_objective_gradient,
        {
            "nonconvex_weight": float(weight),
            "target_utilization": TARGET_UTILIZATION,
        },
    )

    solver_success = bool(result.success)
    feasible = bool(metrics["validation"]["overall_pass"])
    converged = bool(
        solver_success and residual <= OPTIMALITY_TOLERANCE
    )
    accepted = bool(feasible and converged)

    reasons = []

    if not solver_success:
        reasons.append(f"solver did not converge: {result.message}")

    if not feasible:
        reasons.append(
            "infeasible: "
            f"eq={metrics['validation']['max_equality_violation']:.3e}, "
            f"ineq={metrics['validation']['max_inequality_violation']:.3e}, "
            f"min={metrics['validation']['minimum_variable']:.3e}"
        )

    if not converged:
        reasons.append(
            f"first-order residual {residual:.3e} > "
            f"{OPTIMALITY_TOLERANCE:.1e}"
        )

    if not reasons:
        reasons.append("accepted: feasible and converged")

    record = {
        "scenario": scenario,
        "quartic_weight": float(weight),
        "initialization": initialization,
        "initialization_label": INITIALIZATION_LABELS[initialization],
        "init_feasible": bool(init_feasible),
        "init_total_objective": float(init_objective),
        "solver_success": solver_success,
        "solver_status": str(result.message),
        "solver_message": str(result.message),
        "iterations": int(getattr(result, "nit", 0) or 0),
        "runtime_seconds": float(runtime),
        "operating_cost": metrics["operating_cost"],
        "total_objective": float(metrics["components"]["total_cost"]),
        "regularization_penalty": float(
            metrics["components"]["weighted_nonconvex_cost"]
        ),
        "fulfilment_rate_percent": metrics["fulfilment_rate_percent"],
        "mean_warehouse_utilization": metrics[
            "mean_warehouse_utilization"
        ],
        "mean_cross_warehouse_variance": metrics[
            "mean_cross_warehouse_variance"
        ],
        "max_cross_warehouse_variance": metrics[
            "max_cross_warehouse_variance"
        ],
        "utilization_target_mae": metrics["utilization_target_mae"],
        "max_target_deviation": metrics["max_target_deviation"],
        "feasible": feasible,
        "converged": converged,
        "accepted": accepted,
        "max_equality_violation": float(
            metrics["validation"]["max_equality_violation"]
        ),
        "max_inequality_violation": float(
            metrics["validation"]["max_inequality_violation"]
        ),
        "max_inventory_balance_error": float(
            metrics["validation"]["max_inventory_balance_error"]
        ),
        "max_demand_balance_error": float(
            metrics["validation"]["max_demand_balance_error"]
        ),
        "max_warehouse_capacity_violation": float(
            metrics["validation"]["max_warehouse_capacity_violation"]
        ),
        "max_supplier_capacity_violation": float(
            metrics["validation"]["max_supplier_capacity_violation"]
        ),
        "minimum_variable": float(
            metrics["validation"]["minimum_variable"]
        ),
        "max_procurement_beyond_horizon": float(
            metrics["validation"]["max_procurement_beyond_horizon"]
        ),
        "solver_optimality": float(
            getattr(result, "optimality", np.nan)
        ),
        "first_order_optimality_residual": float(residual),
        "optimality_threshold": float(OPTIMALITY_TOLERANCE),
        "feasibility_tolerance": float(FEASIBILITY_TOLERANCE),
        "total_demand": metrics["total_demand"],
        "total_shortage": metrics["total_shortage"],
        "data_fingerprint": fingerprint,
        "notes": " | ".join(reasons),
        "rejection_reasons": "" if accepted else " | ".join(reasons),
        "utilization": metrics["utilization"],
    }

    return record


def failed_quartic_record(
    scenario,
    weight,
    initialization,
    init_feasible,
    init_objective,
    runtime,
    fingerprint,
    error,
    stage,
):
    """Record an exception without inventing objective values."""

    record = {column: np.nan for column in QUARTIC_ALL_RUNS_COLUMNS}
    record.update({
        "scenario": scenario,
        "quartic_weight": float(weight),
        "initialization": initialization,
        "initialization_label": INITIALIZATION_LABELS[initialization],
        "init_feasible": bool(init_feasible),
        "init_total_objective": init_objective,
        "solver_success": False,
        "solver_status": "failed",
        "solver_message": f"{type(error).__name__}: {error}",
        "iterations": 0,
        "runtime_seconds": float(runtime),
        "feasible": False,
        "converged": False,
        "accepted": False,
        "solver_optimality": np.nan,
        "first_order_optimality_residual": np.nan,
        "optimality_threshold": float(OPTIMALITY_TOLERANCE),
        "feasibility_tolerance": float(FEASIBILITY_TOLERANCE),
        "data_fingerprint": fingerprint,
        "notes": f"{stage} failed: {type(error).__name__}: {error}",
        "rejection_reasons": (
            f"{stage} failed: {type(error).__name__}: {error}"
        ),
    })

    return record


def build_solver_diagnostics(all_runs):
    """Project the run table onto the solver-diagnostics schema."""

    diagnostics = all_runs.copy()

    for column in SOLVER_DIAGNOSTICS_COLUMNS:
        if column not in diagnostics.columns:
            diagnostics[column] = np.nan

    return diagnostics[SOLVER_DIAGNOSTICS_COLUMNS]


def build_three_model_comparison(
    base_records, summary, all_runs
):
    """Build the LP / convex-variance / quartic comparison table."""

    rows = []

    for record in base_records:
        rows.append({
            "scenario": record["scenario"],
            "model": record["model"],
            "selection": (
                "LP baseline"
                if record["model"] == "LP"
                else "Convex variance (criterion E)"
            ),
            "quartic_weight": 0.0,
            "initialization": "",
            "lambda_value": record["lambda_value"],
            "operating_cost": record["operating_cost"],
            "fulfilment_rate_percent": record[
                "fulfilment_rate_percent"
            ],
            "mean_warehouse_utilization": record[
                "mean_warehouse_utilization"
            ],
            "mean_cross_warehouse_variance": record[
                "mean_cross_warehouse_variance"
            ],
            "utilization_target_mae": record["utilization_target_mae"],
            "max_target_deviation": record["max_target_deviation"],
            "feasible": record["feasible"],
            "converged": record["converged"],
            "solver_status": record["solver_status"],
            "first_order_optimality_residual": record[
                "first_order_optimality_residual"
            ],
            "runtime_seconds": record["runtime_seconds"],
        })

    for row in summary.itertuples():
        rows.append({
            "scenario": row.scenario,
            "model": "Quartic",
            "selection": "Quartic weight grid (best init per weight)",
            "quartic_weight": float(row.quartic_weight),
            "initialization": row.best_initialization,
            "lambda_value": 0.0,
            "operating_cost": row.operating_cost,
            "fulfilment_rate_percent": row.fulfilment_rate_percent,
            "mean_warehouse_utilization": row.mean_warehouse_utilization,
            "mean_cross_warehouse_variance": (
                row.mean_cross_warehouse_variance
            ),
            "utilization_target_mae": row.utilization_target_mae,
            "max_target_deviation": row.max_target_deviation,
            "feasible": row.accepted_count > 0,
            "converged": row.converged_count > 0,
            "solver_status": row.solver_status,
            "first_order_optimality_residual": (
                row.first_order_optimality_residual
            ),
            "runtime_seconds": row.runtime_seconds,
        })

    # One documented selected quartic run per scenario: the accepted run with
    # the lowest mean absolute target deviation.  Ties break on operating cost
    # and then total objective.  This is a selection from tested runs, not a
    # global-optimality claim.
    frame = all_runs.copy()
    frame["feasible"] = frame["feasible"].fillna(False).astype(bool)
    frame["converged"] = frame["converged"].fillna(False).astype(bool)
    frame["accepted"] = frame["accepted"].fillna(False).astype(bool)

    for scenario in SCENARIOS:
        scenario_frame = frame[frame["scenario"] == scenario]
        accepted = scenario_frame[scenario_frame["accepted"]]

        if len(accepted):
            selected = accepted.sort_values(
                [
                    "utilization_target_mae",
                    "operating_cost",
                    "total_objective",
                ],
                na_position="last",
            ).iloc[0]
        else:
            feasible = scenario_frame[scenario_frame["feasible"]]

            if not len(feasible):
                continue

            selected = feasible.sort_values(
                ["utilization_target_mae", "operating_cost"],
                na_position="last",
            ).iloc[0]

        rows.append({
            "scenario": scenario,
            "model": "Quartic",
            "selection": (
                "Quartic selected (lowest target deviation "
                "among accepted runs)"
            ),
            "quartic_weight": float(selected["quartic_weight"]),
            "initialization": selected["initialization"],
            "lambda_value": 0.0,
            "operating_cost": selected["operating_cost"],
            "fulfilment_rate_percent": selected[
                "fulfilment_rate_percent"
            ],
            "mean_warehouse_utilization": selected[
                "mean_warehouse_utilization"
            ],
            "mean_cross_warehouse_variance": selected[
                "mean_cross_warehouse_variance"
            ],
            "utilization_target_mae": selected["utilization_target_mae"],
            "max_target_deviation": selected["max_target_deviation"],
            "feasible": bool(selected["feasible"]),
            "converged": bool(selected["converged"]),
            "solver_status": selected["solver_status"],
            "first_order_optimality_residual": selected[
                "first_order_optimality_residual"
            ],
            "runtime_seconds": selected["runtime_seconds"],
        })

    comparison = pd.DataFrame(
        rows, columns=THREE_MODEL_COMPARISON_COLUMNS
    )
    comparison["_scenario_order"] = comparison["scenario"].map({
        scenario: index for index, scenario in enumerate(SCENARIOS)
    })
    comparison = comparison.sort_values(
        ["_scenario_order", "model", "quartic_weight"]
    ).drop(columns="_scenario_order")

    return comparison.reset_index(drop=True)


def cross_check_base_models(base_records, authoritative, lambdas):
    """Verify fresh LP and variance runs reproduce the saved 39-run values."""

    rows = []

    for scenario in SCENARIOS:
        fresh_lp = next(
            record for record in base_records
            if record["scenario"] == scenario and record["model"] == "LP"
        )
        saved_lp = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "LP")
        ].iloc[0]

        rows.append({
            "scenario": scenario,
            "comparison": "LP fresh vs 39-run LP",
            "saved_run": "LP",
            "fresh_operating_cost": fresh_lp["operating_cost"],
            "saved_operating_cost": float(saved_lp["operating_cost"]),
            "operating_cost_delta": float(
                fresh_lp["operating_cost"] - saved_lp["operating_cost"]
            ),
            "fresh_variance": fresh_lp[
                "mean_cross_warehouse_variance"
            ],
            "saved_variance": float(
                saved_lp["mean_cross_warehouse_variance"]
            ),
            "variance_delta": float(
                fresh_lp["mean_cross_warehouse_variance"]
                - saved_lp["mean_cross_warehouse_variance"]
            ),
            "pass": bool(
                np.isclose(
                    fresh_lp["operating_cost"],
                    saved_lp["operating_cost"],
                    rtol=0.0,
                    atol=1e-6,
                )
                and np.isclose(
                    fresh_lp["mean_cross_warehouse_variance"],
                    saved_lp["mean_cross_warehouse_variance"],
                    rtol=0.0,
                    atol=1e-12,
                )
            ),
        })

        lam = lambdas[scenario]
        fresh_var = next(
            record for record in base_records
            if record["scenario"] == scenario
            and record["model"] == "Variance"
        )
        saved_var = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "NCO")
            & np.isclose(authoritative["lambda_value"], lam)
        ].iloc[0]

        rows.append({
            "scenario": scenario,
            "comparison": "Variance fresh vs 39-run selected run",
            "saved_run": str(saved_var["run"]),
            "fresh_operating_cost": fresh_var["operating_cost"],
            "saved_operating_cost": float(saved_var["operating_cost"]),
            "operating_cost_delta": float(
                fresh_var["operating_cost"]
                - saved_var["operating_cost"]
            ),
            "fresh_variance": fresh_var[
                "mean_cross_warehouse_variance"
            ],
            "saved_variance": float(
                saved_var["mean_cross_warehouse_variance"]
            ),
            "variance_delta": float(
                fresh_var["mean_cross_warehouse_variance"]
                - saved_var["mean_cross_warehouse_variance"]
            ),
            "pass": bool(
                np.isclose(
                    fresh_var["operating_cost"],
                    saved_var["operating_cost"],
                    rtol=0.0,
                    atol=1e-6,
                )
                and np.isclose(
                    fresh_var["mean_cross_warehouse_variance"],
                    saved_var["mean_cross_warehouse_variance"],
                    rtol=0.0,
                    atol=1e-12,
                )
            ),
        })

    return pd.DataFrame(rows)


def _plot_weight_metric(all_runs, column, ylabel, filename, log_y=False):
    """Plot a metric against the quartic weight for both initializations."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    markers = {"lp_warm_start": "o", "greedy_feasible": "s"}
    colors = {"lp_warm_start": "#1f77b4", "greedy_feasible": "#2ca02c"}

    for axis, scenario in zip(axes, SCENARIOS):
        scenario_frame = all_runs[all_runs["scenario"] == scenario]

        for initialization in INITIALIZATIONS:
            subset = scenario_frame[
                scenario_frame["initialization"] == initialization
            ].sort_values("quartic_weight")

            if not len(subset):
                continue

            axis.plot(
                subset["quartic_weight"],
                subset[column],
                marker=markers[initialization],
                linewidth=1.4,
                color=colors[initialization],
                label=INITIALIZATION_LABELS[initialization],
            )

        axis.set_xscale("log")
        axis.set_title(f"{scenario.capitalize()} demand")
        axis.set_xlabel("Quartic weight (log scale)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.3, which="both")
        axis.legend(fontsize=8)

        if log_y:
            axis.set_yscale("log")

    fig.suptitle(
        f"Quartic weight vs {ylabel.lower()} (8-day horizon)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160)
    plt.close(fig)


def plot_weight_operating_cost(all_runs):
    _plot_weight_metric(
        all_runs,
        "operating_cost",
        "Operating cost (regularizer excluded)",
        "weight_vs_operating_cost.png",
    )


def plot_weight_target_deviation(all_runs):
    _plot_weight_metric(
        all_runs,
        "utilization_target_mae",
        "Mean absolute deviation from 0.45 target",
        "weight_vs_target_deviation.png",
    )


def plot_weight_utilization_variance(all_runs):
    _plot_weight_metric(
        all_runs,
        "mean_cross_warehouse_variance",
        "Mean cross-warehouse utilization variance",
        "weight_vs_utilization_variance.png",
        log_y=True,
    )


def plot_three_objective_comparison(comparison):
    """Grouped bars comparing LP, convex variance and selected quartic."""

    selected = comparison[
        comparison["selection"].isin(
            [
                "LP baseline",
                "Convex variance (criterion E)",
                "Quartic selected (lowest target deviation "
                "among accepted runs)",
            ]
        )
    ].copy()

    labels = {
        "LP baseline": "LP",
        "Convex variance (criterion E)": "Convex variance",
        "Quartic selected (lowest target deviation "
        "among accepted runs)": "Quartic (selected)",
    }
    selected["label"] = selected["selection"].map(labels)

    metrics = [
        ("operating_cost", "Operating cost"),
        (
            "utilization_target_mae",
            "Mean absolute deviation from 0.45",
        ),
        (
            "mean_cross_warehouse_variance",
            "Mean cross-warehouse variance",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    for axis, (column, title) in zip(axes, metrics):
        pivot = selected.pivot(
            index="scenario", columns="label", values=column
        ).loc[list(SCENARIOS)]

        pivot.plot(kind="bar", ax=axis, width=0.75)
        axis.set_title(title)
        axis.set_xlabel("")
        axis.grid(axis="y", alpha=0.3)
        axis.legend(fontsize=8)

        if column == "mean_cross_warehouse_variance":
            axis.set_yscale("log")

    fig.suptitle(
        "LP vs convex variance vs selected quartic: three objectives",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "three_objective_comparison.png", dpi=160)
    plt.close(fig)


def plot_initialization_comparison(all_runs):
    """Scatter of LP-start and greedy-start total objectives."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    for axis, scenario in zip(axes, SCENARIOS):
        scenario_frame = all_runs[all_runs["scenario"] == scenario]
        lp = scenario_frame[
            scenario_frame["initialization"] == "lp_warm_start"
        ].set_index("quartic_weight")
        greedy = scenario_frame[
            scenario_frame["initialization"] == "greedy_feasible"
        ].set_index("quartic_weight")

        common = sorted(set(lp.index) & set(greedy.index))

        axis.scatter(
            lp.loc[common, "total_objective"],
            greedy.loc[common, "total_objective"],
            color="#2ca02c",
            s=55,
        )

        for weight in common:
            axis.annotate(
                f"{weight:g}",
                (
                    lp.loc[weight, "total_objective"],
                    greedy.loc[weight, "total_objective"],
                ),
                fontsize=7,
                alpha=0.75,
            )

        finite = pd.concat(
            [
                lp.loc[common, "total_objective"],
                greedy.loc[common, "total_objective"],
            ]
        ).dropna()

        if len(finite):
            lower = float(finite.min())
            upper = float(finite.max())
            axis.plot(
                [lower, upper],
                [lower, upper],
                color="black",
                linestyle="--",
                linewidth=1.0,
                label="Equal objective",
            )

        axis.set_title(f"{scenario.capitalize()} demand")
        axis.set_xlabel("LP warm-start total objective")
        axis.set_ylabel("Greedy-start total objective")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    fig.suptitle(
        "Multiple initialization comparison (labels show quartic weight)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(
        OUTPUT_DIR / "initialization_comparison.png", dpi=160
    )
    plt.close(fig)


def write_artifact_readme(
    all_runs,
    summary,
    comparison,
    cross_checks,
    fingerprints,
    lambdas,
    metadata,
):
    """Write an artifact-level README from the actual outputs."""

    accepted = all_runs["accepted"].fillna(False).astype(bool)
    feasible = all_runs["feasible"].fillna(False).astype(bool)
    converged = all_runs["converged"].fillna(False).astype(bool)

    lines = [
        "# Quartic Study: Multi-Weight Target-Utilization Experiment",
        "",
        "Generated by `experiments/quartic_study/run_quartic_study.py`.",
        "",
        "## Command",
        "",
        "```bash",
        "python experiments/quartic_study/run_quartic_study.py",
        "```",
        "",
        "## Design",
        "",
        f"- Demand scenarios: {', '.join(SCENARIOS)}.",
        f"- Horizon: {HORIZON_DAYS} days.",
        f"- Target utilization: {TARGET_UTILIZATION}.",
        "- Quartic weights: "
        + ", ".join(f"{weight:g}" for weight in build_weight_grid())
        + ".",
        f"- Weight rationale: {WEIGHT_GRID_RATIONALE}",
        "- Initializations per scenario and weight: "
        + ", ".join(INITIALIZATION_LABELS[name] for name in INITIALIZATIONS)
        + ".",
        "- Solver: SciPy `trust-constr` with BFGS Hessian approximation.",
        f"- Solver `gtol`/`xtol`: {SOLVER_GTOL:g}.",
        f"- Independent optimality threshold: {OPTIMALITY_TOLERANCE:g}.",
        f"- Active-set tolerance for the optimality check: "
        f"{ACTIVE_SET_TOLERANCE:g}.",
        f"- Feasibility tolerance: {FEASIBILITY_TOLERANCE:g}.",
        "",
        "## Inputs",
        "",
        "| Scenario | Demand column | Total demand | Fingerprint |",
        "|---|---|---:|---|",
    ]

    for scenario in SCENARIOS:
        total = float(
            all_runs[all_runs["scenario"] == scenario]["total_demand"]
            .dropna()
            .iloc[0]
        )
        lines.append(
            f"| {scenario} | `{DEMAND_SCENARIOS[scenario]}` | "
            f"{total:,.6f} | `{fingerprints[scenario][:16]}...` |"
        )

    lines += [
        "",
        "Selected variance lambdas (criterion E, existing 39-run study): "
        + ", ".join(
            f"{scenario}={lambdas[scenario]:g}" for scenario in SCENARIOS
        )
        + ".",
        "",
        "## Run counts",
        "",
        f"- Quartic runs: {len(all_runs)}.",
        f"- Feasible runs: {int(feasible.sum())}.",
        f"- Converged runs: {int(converged.sum())}.",
        f"- Accepted (feasible and converged) runs: {int(accepted.sum())}.",
        f"- Failed or rejected runs: {int((~accepted).sum())}.",
        "",
        "## Summary by scenario and weight",
        "",
        "| Scenario | Weight | Runs | Feasible | Converged | Accepted | "
        "Best init | Operating cost | Target MAE | Variance |",
        "|---|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]

    for row in summary.itertuples():
        lines.append(
            f"| {row.scenario} | {row.quartic_weight:g} | "
            f"{row.run_count} | {row.feasible_count} | "
            f"{row.converged_count} | {row.accepted_count} | "
            f"{row.best_initialization} | "
            f"{row.operating_cost:,.6f} | "
            f"{row.utilization_target_mae:.6f} | "
            f"{row.mean_cross_warehouse_variance:.6e} |"
        )

    lines += [
        "",
        "## Selected three-model comparison",
        "",
        "| Scenario | Selection | Weight | Operating cost | "
        "Fulfilment % | Mean util. | Variance | Target MAE | "
        "Feasible | Converged |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]

    selected = comparison[
        comparison["selection"].isin(
            [
                "LP baseline",
                "Convex variance (criterion E)",
                "Quartic selected (lowest target deviation "
                "among accepted runs)",
            ]
        )
    ]

    for row in selected.itertuples():
        weight = (
            f"{row.quartic_weight:g}" if row.model == "Quartic" else ""
        )
        lines.append(
            f"| {row.scenario} | {row.selection} | {weight} | "
            f"{row.operating_cost:,.6f} | "
            f"{row.fulfilment_rate_percent:.6f} | "
            f"{row.mean_warehouse_utilization:.6f} | "
            f"{row.mean_cross_warehouse_variance:.6e} | "
            f"{row.utilization_target_mae:.6f} | "
            f"{'yes' if row.feasible else 'no'} | "
            f"{'yes' if row.converged else 'no'} |"
        )

    lines += [
        "",
        "## Independent feasibility checks (all quartic runs)",
        "",
        f"- Maximum equality violation: "
        f"`{float(all_runs['max_equality_violation'].max()):.6e}`.",
        f"- Maximum inequality violation: "
        f"`{float(all_runs['max_inequality_violation'].max()):.6e}`.",
        f"- Minimum decision variable: "
        f"`{float(all_runs['minimum_variable'].min()):.6e}`.",
        f"- Maximum procurement beyond the horizon: "
        f"`{float(all_runs['max_procurement_beyond_horizon'].max()):.6e}`.",
        "",
        "## Cross-checks against the existing 39-run study",
        "",
        "| Scenario | Check | Saved run | Operating-cost delta | "
        "Variance delta | Pass |",
        "|---|---|---|---:|---:|---|",
    ]

    for _, row in cross_checks.iterrows():
        lines.append(
            f"| {row['scenario']} | {row['comparison']} | "
            f"`{row['saved_run']}` | "
            f"{row['operating_cost_delta']:.3e} | "
            f"{row['variance_delta']:.3e} | "
            f"{'yes' if row['pass'] else 'no'} |"
        )

    lines += [
        "",
        "## Files",
        "",
        "- `quartic_all_runs.csv`: every quartic run, including failed and",
        "  unconverged runs.",
        "- `quartic_summary.csv`: one row per scenario and weight.",
        "- `solver_diagnostics.csv`: termination, feasibility and optimality",
        "  diagnostics per run.",
        "- `three_model_comparison.csv`: LP, convex variance and quartic",
        "  comparison rows.",
        "- `cross_checks.csv`: fresh LP/variance versus saved 39-run values.",
        "- `experiment_metadata.json`: settings, fingerprints and counts.",
        "- `weight_vs_operating_cost.png`.",
        "- `weight_vs_target_deviation.png`.",
        "- `weight_vs_utilization_variance.png`.",
        "- `three_objective_comparison.png`.",
        "- `initialization_comparison.png`.",
        "- `solver_logs/`: verbose solver output for every run.",
        "",
        "## Interpretation limits",
        "",
        "- The quartic objective is non-convex. Every reported solution is a",
        "  local solution from trust-constr, not a global optimum.",
        "- A feasible run is not automatically converged: feasibility and",
        "  first-order optimality are reported separately.",
        "- The existing 39-run convex variance experiment is preserved as a",
        "  separate benchmark and is not mixed with the quartic weight sweep.",
        "",
    ]

    (OUTPUT_DIR / "README.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOLVER_LOG_DIR.mkdir(parents=True, exist_ok=True)

    weights = validate_weight_grid(build_weight_grid())
    lambdas = load_selected_variance_lambdas()
    authoritative = load_authoritative_results()

    print("=" * 88)
    print("MULTI-WEIGHT QUARTIC TARGET-UTILIZATION STUDY")
    print("=" * 88)
    print(f"  Weights: {', '.join(f'{weight:g}' for weight in weights)}")
    print(f"  Initializations: {', '.join(INITIALIZATIONS)}")

    data_by_scenario = {}
    fingerprints = {}
    base_records = []
    quartic_records = []
    solver_logs = {}
    input_checks = []

    for scenario in SCENARIOS:
        print(f"\n[{scenario.upper()} DEMAND]")

        data = prepare_optimization_data(
            PROJECT_ROOT,
            horizon_days=HORIZON_DAYS,
            demand_scenario=scenario,
        )
        data_by_scenario[scenario] = data
        fingerprints[scenario] = fingerprint_data(data)

        print(
            f"  Total demand: {np.sum(data['demand']):,.6f} | "
            f"fingerprint: {fingerprints[scenario][:16]}..."
        )

        # -------------------------------------------------------------
        # 1. LP baseline.
        # -------------------------------------------------------------

        lp_solution, lp_runtime, lp_log = run_with_timing(
            solve_supply_chain_lp, data=data
        )
        solver_logs[f"{scenario}_lp.log"] = lp_log

        lp_record = evaluate_base_model(
            scenario,
            "LP",
            lp_solution,
            data,
            lp_runtime,
            fingerprints[scenario],
        )
        base_records.append(lp_record)
        input_checks.append({
            "scenario": scenario,
            "model": "LP",
            "checks": validate_solution(lp_solution, data)["checks"],
        })

        print(
            f"  LP: cost={lp_record['operating_cost']:,.6f} | "
            f"feasible={lp_record['feasible']} | "
            f"converged={lp_record['converged']}"
        )

        # -------------------------------------------------------------
        # 2. Convex variance benchmark at criterion-E lambda.
        # -------------------------------------------------------------

        lam = lambdas[scenario]
        variance_solution, variance_runtime, variance_log = run_with_timing(
            solve_pareto_nco,
            data=data,
            objective_function=partial(
                calculate_balance_objective, balance_weight=lam
            ),
            gradient_function=partial(
                calculate_balance_gradient, balance_weight=lam
            ),
            max_iterations=MAX_ITERATIONS,
            tolerance=SOLVER_GTOL,
            initial_solution=lp_solution,
        )
        solver_logs[f"{scenario}_variance_lambda_{lam:g}.log"] = (
            variance_log
        )

        variance_record = evaluate_base_model(
            scenario,
            "Variance",
            variance_solution,
            data,
            variance_runtime,
            fingerprints[scenario],
            lambda_value=lam,
        )
        base_records.append(variance_record)
        input_checks.append({
            "scenario": scenario,
            "model": "Variance",
            "checks": validate_solution(
                variance_solution, data
            )["checks"],
        })

        print(
            f"  Variance (lambda={lam:g}): "
            f"cost={variance_record['operating_cost']:,.6f} | "
            f"feasible={variance_record['feasible']} | "
            f"converged={variance_record['converged']}"
        )

        # -------------------------------------------------------------
        # 3. Quartic weight sweep from two feasible starts.
        # -------------------------------------------------------------

        greedy_arrays = create_initial_solution(data)
        greedy_solution = {
            "procurement": greedy_arrays[0],
            "shipments": greedy_arrays[1],
            "inventory": greedy_arrays[2],
            "shortage": greedy_arrays[3],
        }

        initial_solutions = {
            "lp_warm_start": lp_solution,
            "greedy_feasible": greedy_solution,
        }
        initial_validations = {
            name: validate_solution(solution, data)
            for name, solution in initial_solutions.items()
        }

        for name, validation in initial_validations.items():
            print(
                f"  Initialization {name}: "
                f"feasible={validation['overall_pass']} | "
                f"eq={validation['max_equality_violation']:.3e} | "
                f"ineq={validation['max_inequality_violation']:.3e}"
            )

            if not validation["overall_pass"]:
                raise RuntimeError(
                    f"Initialization {name} for {scenario} is not feasible"
                )

        for weight in weights:
            for initialization in INITIALIZATIONS:
                initial_solution = initial_solutions[initialization]
                initial_validation = initial_validations[initialization]

                initial_components = calculate_objective(
                    np.asarray(initial_solution["procurement"], float),
                    np.asarray(initial_solution["shipments"], float),
                    np.asarray(initial_solution["inventory"], float),
                    np.asarray(initial_solution["shortage"], float),
                    data,
                    nonconvex_weight=weight,
                    target_utilization=TARGET_UTILIZATION,
                )
                initial_objective = float(
                    initial_components["total_cost"]
                )

                log_name = (
                    f"{scenario}_quartic_w{weight:g}_{initialization}.log"
                )

                try:
                    solution, runtime, log_text = run_with_timing(
                        solve_supply_chain_sparse,
                        data=data,
                        nonconvex_weight=weight,
                        target_utilization=TARGET_UTILIZATION,
                        max_iterations=MAX_ITERATIONS,
                        tolerance=SOLVER_GTOL,
                        initial_solution=initial_solution,
                    )
                    solver_logs[log_name] = log_text
                except Exception as error:  # noqa: BLE001
                    runtime = float(
                        getattr(error, "runtime_seconds", 0.0)
                    )
                    solver_logs[log_name] = (
                        getattr(error, "solver_log", "")
                        or f"{type(error).__name__}: {error}"
                    )
                    record = failed_quartic_record(
                        scenario,
                        weight,
                        initialization,
                        initial_validation["overall_pass"],
                        initial_objective,
                        runtime,
                        fingerprints[scenario],
                        error,
                        "solve",
                    )
                else:
                    try:
                        record = evaluate_quartic_run(
                            scenario,
                            weight,
                            initialization,
                            initial_validation["overall_pass"],
                            initial_objective,
                            solution,
                            data,
                            runtime,
                            fingerprints[scenario],
                        )
                    except Exception as error:  # noqa: BLE001
                        record = failed_quartic_record(
                            scenario,
                            weight,
                            initialization,
                            initial_validation["overall_pass"],
                            initial_objective,
                            runtime,
                            fingerprints[scenario],
                            error,
                            "evaluation",
                        )

                quartic_records.append(record)

                print(
                    f"    w={weight:<8g} {initialization:<16} "
                    f"cost={record.get('operating_cost', np.nan):,.6f} | "
                    f"mae={record.get('utilization_target_mae', np.nan):.6f} | "
                    f"feasible={record.get('feasible')} | "
                    f"converged={record.get('converged')} | "
                    f"status={record.get('solver_status')}"
                )

    all_runs = pd.DataFrame(
        quartic_records, columns=QUARTIC_ALL_RUNS_COLUMNS
    )
    summary = summarize_quartic_runs(all_runs)
    diagnostics = build_solver_diagnostics(all_runs)
    comparison = build_three_model_comparison(
        base_records, summary, all_runs
    )
    cross_checks = cross_check_base_models(
        base_records, authoritative, lambdas
    )
    input_matches = verify_same_inputs(data_by_scenario, fingerprints)

    # -----------------------------------------------------------------
    # Write tabular outputs.
    # -----------------------------------------------------------------

    all_runs.to_csv(OUTPUT_DIR / "quartic_all_runs.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "quartic_summary.csv", index=False)
    diagnostics.to_csv(
        OUTPUT_DIR / "solver_diagnostics.csv", index=False
    )
    comparison.to_csv(
        OUTPUT_DIR / "three_model_comparison.csv", index=False
    )
    cross_checks.to_csv(OUTPUT_DIR / "cross_checks.csv", index=False)

    for name, text in solver_logs.items():
        (SOLVER_LOG_DIR / name).write_text(text, encoding="utf-8")

    feasible = all_runs["feasible"].fillna(False).astype(bool)
    converged = all_runs["converged"].fillna(False).astype(bool)
    accepted = all_runs["accepted"].fillna(False).astype(bool)

    metadata = {
        "experiment": "quartic_study",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": ".",
        "command": (
            "python experiments/quartic_study/run_quartic_study.py"
        ),
        "horizon_days": HORIZON_DAYS,
        "target_utilization": TARGET_UTILIZATION,
        "nonconvex_interval_end": nonconvex_interval_end(
            TARGET_UTILIZATION
        ),
        "weight_grid": list(weights),
        "weight_grid_rationale": WEIGHT_GRID_RATIONALE,
        "initializations": list(INITIALIZATIONS),
        "initialization_labels": INITIALIZATION_LABELS,
        "solver": "scipy.optimize.minimize method=trust-constr, hess=BFGS",
        "solver_gtol": SOLVER_GTOL,
        "solver_xtol": SOLVER_GTOL,
        "max_iterations": MAX_ITERATIONS,
        "feasibility_tolerance": FEASIBILITY_TOLERANCE,
        "optimality_tolerance": OPTIMALITY_TOLERANCE,
        "active_set_tolerance": ACTIVE_SET_TOLERANCE,
        "scenarios": {
            scenario: {
                "demand_column": DEMAND_SCENARIOS[scenario],
                "total_demand": float(
                    np.sum(data_by_scenario[scenario]["demand"])
                ),
                "fingerprint": fingerprints[scenario],
            }
            for scenario in SCENARIOS
        },
        "variance_lambdas": lambdas,
        "authoritative_results": str(
            AUTHORITATIVE_RESULTS.relative_to(PROJECT_ROOT)
        ).replace("\\", "/"),
        "input_fingerprint_checks": input_matches,
        "run_counts": {
            "quartic_total": int(len(all_runs)),
            "quartic_feasible": int(feasible.sum()),
            "quartic_converged": int(converged.sum()),
            "quartic_accepted": int(accepted.sum()),
            "quartic_failed_or_rejected": int((~accepted).sum()),
            "base_lp": int(
                sum(record["model"] == "LP" for record in base_records)
            ),
            "base_variance": int(
                sum(
                    record["model"] == "Variance"
                    for record in base_records
                )
            ),
        },
        "cross_checks": {
            "all_pass": bool(cross_checks["pass"].all()),
            "rows": cross_checks.to_dict("records"),
        },
        "notes": [
            "The quartic model is non-convex; every solution is a local "
            "solution from trust-constr, not a global optimum.",
            "Feasibility and first-order optimality are validated "
            "independently and reported separately.",
            "Failed and unconverged runs are preserved in "
            "quartic_all_runs.csv and solver_diagnostics.csv.",
            "The existing 39-run convex variance experiment is a separate "
            "benchmark and is not mixed with this quartic weight sweep.",
            "Operating cost excludes the model-specific regularizer.",
        ],
    }

    (OUTPUT_DIR / "experiment_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    plot_weight_operating_cost(all_runs)
    plot_weight_target_deviation(all_runs)
    plot_weight_utilization_variance(all_runs)
    plot_three_objective_comparison(comparison)
    plot_initialization_comparison(all_runs)
    write_artifact_readme(
        all_runs,
        summary,
        comparison,
        cross_checks,
        fingerprints,
        lambdas,
        metadata,
    )

    print("\n" + "=" * 88)
    print("QUARTIC STUDY COMPLETE")
    print("=" * 88)
    print(f"  Quartic runs:       {len(all_runs)}")
    print(f"  Feasible runs:      {int(feasible.sum())}")
    print(f"  Converged runs:     {int(converged.sum())}")
    print(f"  Accepted runs:      {int(accepted.sum())}")
    print(f"  Cross-checks pass:  {metadata['cross_checks']['all_pass']}")
    print(f"  Output:             {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
