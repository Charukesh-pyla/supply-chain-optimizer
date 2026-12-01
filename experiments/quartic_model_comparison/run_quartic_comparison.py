#!/usr/bin/env python
"""Compare the LP baseline, the convex variance model, and the quartic model.

The three models are solved on identical 8-day inputs for the low, expected
and high demand scenarios:

* ``LP``: the operating-cost linear program (no regularizer).
* ``Variance``: the convex variance-regularized model from the existing
  39-run Pareto experiment, re-solved at the lambda selected by that
  experiment's criterion E (best normalized trade-off).
* ``Quartic``: the existing production non-convex model
  ``sum_{w,t} (u_{w,t}^2 - rho^2)^2`` with its default weight of 1.0.

Every returned solution is re-checked independently with
``validation_utils.validate_solution``. The quartic model is non-convex, so
its solution is a local solution and no global-optimality claim is made.
The existing 39-run results are read-only and are copied into the comparison
table without modification.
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
from supply_chain_optimizer.optimization.sparse_solver import (  # noqa: E402
    solve_supply_chain_sparse,
)
from pareto_objective import (  # noqa: E402
    calculate_balance_gradient,
    calculate_balance_objective,
)
from pareto_solver import solve_pareto_nco  # noqa: E402
from validation_utils import (  # noqa: E402
    FEASIBILITY_TOLERANCE,
    TARGET_UTILIZATION,
    fingerprint_data,
    utilization_matrix,
    validate_solution,
)


OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "quartic_model_comparison"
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

SCENARIOS = ("low", "expected", "high")
HORIZON_DAYS = 8
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6
QUARTIC_WEIGHT = 1.0

MODEL_LABELS = {
    "LP": "LP baseline",
    "Variance": "Convex variance (selected lambda)",
    "Quartic": "Quartic (non-convex, weight=1.0)",
}

RESULT_COLUMNS = [
    "scenario",
    "model",
    "lambda_value",
    "quartic_weight",
    "source",
    "selection_note",
    "solver_success",
    "solver_status",
    "iterations",
    "runtime_seconds",
    "operating_cost",
    "fulfilment_rate_percent",
    "mean_warehouse_utilization",
    "mean_cross_warehouse_variance",
    "max_cross_warehouse_variance",
    "utilization_target_mae",
    "regularization_penalty",
    "total_objective",
    "max_equality_violation",
    "max_inequality_violation",
    "max_inventory_balance_error",
    "max_demand_balance_error",
    "max_warehouse_capacity_violation",
    "max_supplier_capacity_violation",
    "minimum_variable",
    "max_procurement_beyond_horizon",
    "feasible",
    "accepted",
    "total_demand",
    "total_shortage",
    "data_fingerprint",
]


def solve_with_timing(function, **kwargs):
    """Run a solver, capture its verbose output, and measure wall time."""

    buffer = io.StringIO()
    start = time.perf_counter()

    with contextlib.redirect_stdout(buffer):
        solution = function(**kwargs)

    runtime = time.perf_counter() - start
    return solution, runtime, buffer.getvalue()


def evaluate_solution(
    scenario,
    model,
    lambda_value,
    quartic_weight,
    solution,
    data,
    runtime,
    source,
    selection_note,
):
    """Independently validate a solution and compute all comparison metrics."""

    result = solution["result"]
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

    if model == "Quartic":
        regularization_penalty = float(
            components.get("weighted_nonconvex_cost", 0.0)
        )
    else:
        regularization_penalty = float(
            components.get("weighted_utilization_variance", 0.0)
        )

    solver_success = bool(result.success)
    feasible = bool(validation["overall_pass"])

    record = {
        "scenario": scenario,
        "model": model,
        "lambda_value": float(lambda_value),
        "quartic_weight": float(quartic_weight),
        "source": source,
        "selection_note": selection_note,
        "solver_success": solver_success,
        "solver_status": str(result.message),
        "iterations": int(getattr(result, "nit", 0) or 0),
        "runtime_seconds": float(runtime),
        "operating_cost": operating_cost,
        "fulfilment_rate_percent": float(fulfilment),
        "mean_warehouse_utilization": float(np.mean(utilization)),
        "mean_cross_warehouse_variance": float(
            np.mean(daily_variance)
        ),
        "max_cross_warehouse_variance": float(
            np.max(daily_variance)
        ),
        "utilization_target_mae": float(
            np.mean(np.abs(utilization - TARGET_UTILIZATION))
        ),
        "regularization_penalty": regularization_penalty,
        "total_objective": float(components["total_cost"]),
        "max_equality_violation": float(
            validation["max_equality_violation"]
        ),
        "max_inequality_violation": float(
            validation["max_inequality_violation"]
        ),
        "max_inventory_balance_error": float(
            validation["max_inventory_balance_error"]
        ),
        "max_demand_balance_error": float(
            validation["max_demand_balance_error"]
        ),
        "max_warehouse_capacity_violation": float(
            validation["max_warehouse_capacity_violation"]
        ),
        "max_supplier_capacity_violation": float(
            validation["max_supplier_capacity_violation"]
        ),
        "minimum_variable": float(validation["minimum_variable"]),
        "max_procurement_beyond_horizon": float(
            validation["max_procurement_beyond_horizon"]
        ),
        "feasible": feasible,
        "accepted": bool(solver_success and feasible),
        "total_demand": total_demand,
        "total_shortage": total_shortage,
        "data_fingerprint": fingerprint_data(data),
    }

    return record, validation, utilization


def load_selected_variance_lambdas():
    """Read criterion E lambdas from the existing 39-run selection table."""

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


def authoritative_rows(frame, fingerprints):
    """Map the unchanged 39-run rows into the comparison schema."""

    rows = []

    for row in frame.itertuples():
        rows.append({
            "scenario": row.scenario,
            "model": "Variance" if row.method == "NCO" else "LP",
            "lambda_value": float(row.lambda_value),
            "quartic_weight": 0.0,
            "source": "existing 39-run results (unchanged)",
            "selection_note": (
                "LP baseline from the 39-run experiment"
                if row.method == "LP"
                else "Variance-grid run from the 39-run experiment"
            ),
            "solver_success": bool(row.solver_success),
            "solver_status": str(row.solver_message),
            "iterations": int(row.iterations),
            "runtime_seconds": float(row.runtime_seconds),
            "operating_cost": float(row.operating_cost),
            "fulfilment_rate_percent": float(
                row.fulfilment_rate_percent
            ),
            "mean_warehouse_utilization": float(
                row.mean_warehouse_utilization
            ),
            "mean_cross_warehouse_variance": float(
                row.mean_cross_warehouse_variance
            ),
            "max_cross_warehouse_variance": float(
                row.max_cross_warehouse_variance
            ),
            "utilization_target_mae": float(
                row.utilization_target_mae
            ),
            "regularization_penalty": float(
                row.regularization_penalty
            ),
            "total_objective": float(row.objective_value),
            "max_equality_violation": float(
                row.max_equality_violation
            ),
            "max_inequality_violation": float(
                row.max_inequality_violation
            ),
            "max_inventory_balance_error": float(
                row.max_inventory_balance_error
            ),
            "max_demand_balance_error": float(
                row.max_demand_balance_error
            ),
            "max_warehouse_capacity_violation": float(
                row.max_warehouse_capacity_violation
            ),
            "max_supplier_capacity_violation": float(
                row.max_supplier_capacity_violation
            ),
            "minimum_variable": float(row.minimum_variable),
            "max_procurement_beyond_horizon": float(
                row.max_procurement_beyond_horizon
            ),
            "feasible": bool(
                row.sparse_solver_feasible
                if pd.notna(row.sparse_solver_feasible)
                else row.accepted
            ),
            "accepted": bool(row.accepted),
            "total_demand": float(row.total_demand),
            "total_shortage": float(row.total_shortage),
            "data_fingerprint": fingerprints[row.scenario],
        })

    return pd.DataFrame(rows, columns=RESULT_COLUMNS)


def cross_check_lp_and_variance(fresh, authoritative, lambdas):
    """Verify fresh LP and selected-variance runs reproduce saved values."""

    rows = []

    for scenario in SCENARIOS:
        fresh_lp = fresh[
            (fresh["scenario"] == scenario)
            & (fresh["model"] == "LP")
        ].iloc[0]
        saved_lp = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "LP")
        ].iloc[0]

        rows.append({
            "scenario": scenario,
            "comparison": "LP fresh vs 39-run LP",
            "saved_run": "LP",
            "fresh_operating_cost": float(fresh_lp["operating_cost"]),
            "saved_operating_cost": float(saved_lp["operating_cost"]),
            "operating_cost_delta": float(
                fresh_lp["operating_cost"] - saved_lp["operating_cost"]
            ),
            "fresh_variance": float(
                fresh_lp["mean_cross_warehouse_variance"]
            ),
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
        fresh_var = fresh[
            (fresh["scenario"] == scenario)
            & (fresh["model"] == "Variance")
        ].iloc[0]
        saved_var = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "NCO")
            & np.isclose(authoritative["lambda_value"], lam)
        ].iloc[0]

        rows.append({
            "scenario": scenario,
            "comparison": "Variance fresh vs 39-run selected run",
            "saved_run": str(saved_var["run"]),
            "fresh_operating_cost": float(
                fresh_var["operating_cost"]
            ),
            "saved_operating_cost": float(
                saved_var["operating_cost"]
            ),
            "operating_cost_delta": float(
                fresh_var["operating_cost"]
                - saved_var["operating_cost"]
            ),
            "fresh_variance": float(
                fresh_var["mean_cross_warehouse_variance"]
            ),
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


def build_summary(fresh):
    """One row per scenario and model, using the fresh solves."""

    summary = fresh.copy()
    summary["model_label"] = summary["model"].map(MODEL_LABELS)
    summary["scenario"] = pd.Categorical(
        summary["scenario"], categories=list(SCENARIOS), ordered=True
    )
    summary["model"] = pd.Categorical(
        summary["model"],
        categories=["LP", "Variance", "Quartic"],
        ordered=True,
    )
    return summary[
        [
            "scenario",
            "model",
            "model_label",
            "lambda_value",
            "quartic_weight",
            "solver_success",
            "solver_status",
            "iterations",
            "runtime_seconds",
            "operating_cost",
            "fulfilment_rate_percent",
            "mean_warehouse_utilization",
            "mean_cross_warehouse_variance",
            "max_cross_warehouse_variance",
            "utilization_target_mae",
            "regularization_penalty",
            "total_objective",
            "max_equality_violation",
            "max_inequality_violation",
            "max_inventory_balance_error",
            "max_demand_balance_error",
            "max_warehouse_capacity_violation",
            "max_supplier_capacity_violation",
            "minimum_variable",
            "max_procurement_beyond_horizon",
            "feasible",
            "accepted",
            "total_demand",
            "total_shortage",
            "selection_note",
        ]
    ].sort_values(["scenario", "model"]).reset_index(drop=True)


def plot_pareto(all_runs, summary):
    """Operating cost versus mean cross-warehouse variance."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))

    for axis, scenario in zip(axes, SCENARIOS):
        variance = all_runs[
            (all_runs["scenario"] == scenario)
            & (all_runs["model"] == "Variance")
            & (
                all_runs["source"]
                == "existing 39-run results (unchanged)"
            )
        ].sort_values("operating_cost")
        lp = summary[
            (summary["scenario"] == scenario)
            & (summary["model"] == "LP")
        ].iloc[0]
        quartic = summary[
            (summary["scenario"] == scenario)
            & (summary["model"] == "Quartic")
        ].iloc[0]

        axis.plot(
            variance["operating_cost"],
            variance["mean_cross_warehouse_variance"],
            marker="o",
            markersize=4,
            linewidth=1.2,
            color="#1f77b4",
            label="Variance grid (39-run)",
        )
        axis.scatter(
            [lp["operating_cost"]],
            [lp["mean_cross_warehouse_variance"]],
            marker="*",
            s=260,
            color="#d62728",
            zorder=5,
            label="LP baseline",
        )
        axis.scatter(
            [quartic["operating_cost"]],
            [quartic["mean_cross_warehouse_variance"]],
            marker="D",
            s=70,
            color="#2ca02c",
            zorder=5,
            label="Quartic (weight=1.0)",
        )

        axis.set_yscale("log")
        axis.set_title(f"{scenario.capitalize()} demand")
        axis.set_xlabel("Operating cost (regularizer excluded)")
        axis.set_ylabel("Mean cross-warehouse utilization variance")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)

    fig.suptitle(
        "Operating cost vs cross-warehouse balance (8-day horizon)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "operating_cost_vs_variance.png", dpi=160)
    plt.close(fig)


def plot_metric_bars(summary):
    """Grouped bars for the four requested comparison metrics."""

    metrics = [
        ("operating_cost", "Operating cost"),
        ("fulfilment_rate_percent", "Fulfilment rate (%)"),
        ("mean_warehouse_utilization", "Mean warehouse utilization"),
        (
            "mean_cross_warehouse_variance",
            "Mean cross-warehouse variance",
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 9))

    for axis, (column, title) in zip(axes.ravel(), metrics):
        pivot = summary.pivot(
            index="scenario", columns="model", values=column
        ).loc[list(SCENARIOS)]

        pivot.plot(kind="bar", ax=axis, width=0.75)
        axis.set_title(title)
        axis.set_xlabel("")
        axis.grid(axis="y", alpha=0.3)

        if column in (
            "mean_cross_warehouse_variance",
            "mean_warehouse_utilization",
        ):
            axis.set_yscale("log")

        if column == "fulfilment_rate_percent":
            axis.set_ylim(99.99, 100.005)

        axis.legend(fontsize=8)

    fig.suptitle(
        "LP vs convex variance vs quartic: comparison metrics",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_metric_comparison.png", dpi=160)
    plt.close(fig)


def plot_utilization_profiles(profiles):
    """Mean warehouse utilization by day for each model and scenario."""

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    for axis, scenario in zip(axes, SCENARIOS):
        for model, color in (
            ("LP", "#d62728"),
            ("Variance", "#1f77b4"),
            ("Quartic", "#2ca02c"),
        ):
            utilization = profiles[(scenario, model)]
            axis.plot(
                np.arange(1, utilization.shape[1] + 1),
                utilization.mean(axis=0),
                marker="o",
                linewidth=1.5,
                color=color,
                label=MODEL_LABELS[model],
            )

        axis.axhline(
            TARGET_UTILIZATION,
            color="black",
            linestyle="--",
            linewidth=1.0,
            label="Target utilization (0.45)",
        )
        axis.set_title(f"{scenario.capitalize()} demand")
        axis.set_xlabel("Day")
        axis.set_ylabel("Mean utilization across warehouses")
        axis.grid(alpha=0.3)
        axis.legend(fontsize=7)

    fig.suptitle(
        "Mean warehouse utilization profiles (8-day horizon)",
        fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "utilization_profiles.png", dpi=160)
    plt.close(fig)


def write_markdown_summary(summary, cross_checks, fingerprints, lambdas):
    """Write an artifact-level README using the actual computed values."""

    lines = [
        "# Quartic vs Convex Variance vs LP: 8-Day Comparison",
        "",
        "Generated by `experiments/quartic_model_comparison/"
        "run_quartic_comparison.py`.",
        "",
        "## Models",
        "",
        "- **LP baseline:** minimises operating cost with no regularizer.",
        "- **Convex variance:** existing 39-run objective",
        "  `operating cost + lambda * mean_t Var_w(utilization[w,t])`,",
        "  re-solved at the lambda selected by criterion E of that",
        "  experiment.",
        "- **Quartic (non-convex):** existing production objective",
        "  `operating cost + w * sum_{w,t} (u_{w,t}^2 - 0.45^2)^2`",
        "  with the existing default weight `w = 1.0`.",
        "",
        "The quartic term is minimised when each warehouse-day",
        "utilization is at the target level (0.45); the variance term",
        "is minimised when warehouses are balanced against each other",
        "on the same day, independently of the absolute level.",
        "",
        "The quartic model is non-convex. Its result is a local solution",
        "from trust-constr and is **not** claimed to be globally optimal.",
        "",
        "## Inputs",
        "",
        "All models use the same 8-day demand scenarios and the same",
        "network data. Input fingerprints match the existing 39-run",
        "experiment.",
        "",
        "| Scenario | Demand column | Total demand | Fingerprint |",
        "|---|---|---:|---|",
    ]

    for scenario in SCENARIOS:
        total = summary[summary["scenario"] == scenario][
            "total_demand"
        ].iloc[0]
        lines.append(
            f"| {scenario} | `{DEMAND_SCENARIOS[scenario]}` | "
            f"{total:,.6f} | `{fingerprints[scenario][:16]}...` |"
        )

    lines += [
        "",
        "Selected variance lambdas (criterion E, existing 39-run",
        "experiment): "
        + ", ".join(
            f"{scenario}={lambdas[scenario]:g}"
            for scenario in SCENARIOS
        )
        + ".",
        "",
        "## Summary results",
        "",
        "| Scenario | Model | Lambda / weight | Operating cost | Fulfilment % | "
        "Mean util. | Mean variance | Solver | Feasible | Runtime (s) |",
        "|---|---|---:|---:|---:|---:|---:|---|---:|---:|",
    ]

    for row in summary.itertuples():
        weight_label = (
            f"w={row.quartic_weight:g}"
            if row.model == "Quartic"
            else f"{row.lambda_value:g}"
        )
        lines.append(
            f"| {row.scenario} | {row.model_label} | "
            f"{weight_label} | {row.operating_cost:,.6f} | "
            f"{row.fulfilment_rate_percent:.6f} | "
            f"{row.mean_warehouse_utilization:.6f} | "
            f"{row.mean_cross_warehouse_variance:.6e} | "
            f"{'success' if row.solver_success else 'failed'} | "
            f"{'yes' if row.feasible else 'no'} | "
            f"{row.runtime_seconds:.3f} |"
        )

    max_eq = float(summary["max_equality_violation"].max())
    max_ineq = float(summary["max_inequality_violation"].max())
    min_var = float(summary["minimum_variable"].min())
    max_beyond = float(summary["max_procurement_beyond_horizon"].max())

    lines += [
        "",
        "## Independent feasibility checks",
        "",
        f"- Maximum equality violation: `{max_eq:.6e}`.",
        f"- Maximum inequality violation: `{max_ineq:.6e}`.",
        f"- Minimum decision variable: `{min_var:.6e}`.",
        f"- Maximum procurement beyond the horizon: `{max_beyond:.6e}`.",
        f"- Feasibility tolerance: `{FEASIBILITY_TOLERANCE:g}`.",
        "",
        "## Fresh-vs-saved cross-checks",
        "",
        "| Scenario | Check | Saved run | "
        "Operating-cost delta | Variance delta | Pass |",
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
        "- `comparison_summary.csv`: one row per scenario and model.",
        "- `comparison_all_runs.csv`: the unchanged 39-run rows plus the",
        "  three fresh quartic runs.",
        "- `fresh_runs.csv`: the nine fresh runs (3 LP, 3 variance,",
        "  3 quartic).",
        "- `cross_checks.csv`: fresh LP/variance versus saved values.",
        "- `metadata.json`: inputs, solver settings and validation checks.",
        "- `operating_cost_vs_variance.png`.",
        "- `model_metric_comparison.png`.",
        "- `utilization_profiles.png`.",
        "- `solver_logs/`: verbose solver output for every fresh run.",
        "",
        "## Interpretation limits",
        "",
        "- The variance model is represented in the summary by the",
        "  lambda selected by criterion E; the full grid is preserved in",
        "  `comparison_all_runs.csv`.",
        "- The quartic model is a local non-convex solution. A different",
        "  weight or starting point can produce a different local solution.",
        "- Operating cost excludes each model's regularizer so the three",
        "  models remain comparable.",
        "",
    ]

    (OUTPUT_DIR / "README.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "solver_logs").mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("QUARTIC vs CONVEX VARIANCE vs LP: 8-DAY COMPARISON")
    print("=" * 88)

    lambdas = load_selected_variance_lambdas()
    authoritative = load_authoritative_results()

    data_by_scenario = {}
    fingerprints = {}
    fresh_records = []
    profiles = {}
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

        lp_solution, lp_runtime, lp_log = solve_with_timing(
            solve_supply_chain_lp, data=data
        )
        solver_logs[f"{scenario}_lp.log"] = lp_log

        lp_record, lp_validation, lp_utilization = evaluate_solution(
            scenario,
            "LP",
            0.0,
            0.0,
            lp_solution,
            data,
            lp_runtime,
            "fresh solve (this experiment)",
            "Operating-cost optimum; no regularizer.",
        )
        fresh_records.append(lp_record)
        profiles[(scenario, "LP")] = lp_utilization
        input_checks.append({
            "scenario": scenario,
            "model": "LP",
            "checks": lp_validation["checks"],
        })

        print(
            f"  LP: cost={lp_record['operating_cost']:,.6f} | "
            f"variance={lp_record['mean_cross_warehouse_variance']:.6e} | "
            f"feasible={lp_record['feasible']}"
        )

        # -------------------------------------------------------------
        # 2. Convex variance model at the existing criterion-E lambda.
        # -------------------------------------------------------------

        lam = lambdas[scenario]
        objective = partial(
            calculate_balance_objective, balance_weight=lam
        )
        gradient = partial(
            calculate_balance_gradient, balance_weight=lam
        )

        variance_solution, variance_runtime, variance_log = (
            solve_with_timing(
                solve_pareto_nco,
                data=data,
                objective_function=objective,
                gradient_function=gradient,
                max_iterations=MAX_ITERATIONS,
                tolerance=SOLVER_TOLERANCE,
                initial_solution=lp_solution,
            )
        )
        solver_logs[f"{scenario}_variance_lambda_{lam:g}.log"] = (
            variance_log
        )

        variance_record, variance_validation, variance_utilization = (
            evaluate_solution(
                scenario,
                "Variance",
                lam,
                0.0,
                variance_solution,
                data,
                variance_runtime,
                "fresh solve (this experiment)",
                "Lambda selected by criterion E (best normalized "
                "trade-off) in the existing 39-run experiment.",
            )
        )
        fresh_records.append(variance_record)
        profiles[(scenario, "Variance")] = variance_utilization
        input_checks.append({
            "scenario": scenario,
            "model": "Variance",
            "checks": variance_validation["checks"],
        })

        print(
            f"  Variance (lambda={lam:g}): "
            f"cost={variance_record['operating_cost']:,.6f} | "
            f"variance="
            f"{variance_record['mean_cross_warehouse_variance']:.6e} | "
            f"feasible={variance_record['feasible']}"
        )

        # -------------------------------------------------------------
        # 3. Existing quartic non-convex model, default weight 1.0.
        # -------------------------------------------------------------

        quartic_solution, quartic_runtime, quartic_log = (
            solve_with_timing(
                solve_supply_chain_sparse,
                data=data,
                nonconvex_weight=QUARTIC_WEIGHT,
                target_utilization=TARGET_UTILIZATION,
                max_iterations=MAX_ITERATIONS,
                tolerance=SOLVER_TOLERANCE,
                initial_solution=lp_solution,
            )
        )
        solver_logs[f"{scenario}_quartic_weight_1.log"] = quartic_log

        quartic_record, quartic_validation, quartic_utilization = (
            evaluate_solution(
                scenario,
                "Quartic",
                0.0,
                QUARTIC_WEIGHT,
                quartic_solution,
                data,
                quartic_runtime,
                "fresh solve (this experiment)",
                "Existing production quartic regularizer with its "
                "default weight 1.0; local non-convex solution.",
            )
        )
        fresh_records.append(quartic_record)
        profiles[(scenario, "Quartic")] = quartic_utilization
        input_checks.append({
            "scenario": scenario,
            "model": "Quartic",
            "checks": quartic_validation["checks"],
        })

        print(
            f"  Quartic (weight={QUARTIC_WEIGHT:g}): "
            f"cost={quartic_record['operating_cost']:,.6f} | "
            f"variance="
            f"{quartic_record['mean_cross_warehouse_variance']:.6e} | "
            f"feasible={quartic_record['feasible']} | "
            f"status={quartic_record['solver_status']}"
        )

    fresh = pd.DataFrame(fresh_records, columns=RESULT_COLUMNS)
    summary = build_summary(fresh)
    quartic_rows = fresh[fresh["model"] == "Quartic"]
    all_runs = pd.concat(
        [
            authoritative_rows(authoritative, fingerprints),
            quartic_rows,
        ],
        ignore_index=True,
    )
    cross_checks = cross_check_lp_and_variance(
        fresh, authoritative, lambdas
    )
    input_matches = verify_same_inputs(data_by_scenario, fingerprints)

    # -----------------------------------------------------------------
    # Write tabular outputs.
    # -----------------------------------------------------------------

    summary.to_csv(OUTPUT_DIR / "comparison_summary.csv", index=False)
    fresh.to_csv(OUTPUT_DIR / "fresh_runs.csv", index=False)
    all_runs.to_csv(OUTPUT_DIR / "comparison_all_runs.csv", index=False)
    cross_checks.to_csv(OUTPUT_DIR / "cross_checks.csv", index=False)

    for name, text in solver_logs.items():
        (OUTPUT_DIR / "solver_logs" / name).write_text(
            text, encoding="utf-8"
        )

    metadata = {
        "experiment": "quartic_model_comparison",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_root": ".",
        "horizon_days": HORIZON_DAYS,
        "target_utilization": TARGET_UTILIZATION,
        "feasibility_tolerance": FEASIBILITY_TOLERANCE,
        "solver_tolerance": SOLVER_TOLERANCE,
        "max_iterations": MAX_ITERATIONS,
        "quartic_weight": QUARTIC_WEIGHT,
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
        "fresh_run_count": int(len(fresh)),
        "all_run_count": int(len(all_runs)),
        "counts": {
            "fresh_lp": int((fresh["model"] == "LP").sum()),
            "fresh_variance": int(
                (fresh["model"] == "Variance").sum()
            ),
            "fresh_quartic": int(
                (fresh["model"] == "Quartic").sum()
            ),
            "authoritative_variance_grid": int(
                (
                    (all_runs["model"] == "Variance")
                    & (
                        all_runs["source"]
                        == "existing 39-run results (unchanged)"
                    )
                ).sum()
            ),
        },
        "feasibility": {
            "all_fresh_feasible": bool(fresh["feasible"].all()),
            "all_fresh_solver_success": bool(
                fresh["solver_success"].all()
            ),
            "all_fresh_accepted": bool(fresh["accepted"].all()),
            "max_equality_violation": float(
                fresh["max_equality_violation"].max()
            ),
            "max_inequality_violation": float(
                fresh["max_inequality_violation"].max()
            ),
            "minimum_variable": float(
                fresh["minimum_variable"].min()
            ),
            "max_procurement_beyond_horizon": float(
                fresh["max_procurement_beyond_horizon"].max()
            ),
        },
        "cross_checks": {
            "all_pass": bool(cross_checks["pass"].all()),
            "rows": cross_checks.to_dict("records"),
        },
        "notes": [
            "The quartic model is non-convex; results are local "
            "solutions, not global optima.",
            "Operating cost excludes the model-specific regularizer.",
            "The 39-run variance results are copied unchanged.",
            "The summary represents the variance model by the lambda "
            "selected by criterion E in the existing experiment.",
        ],
    }

    (OUTPUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    plot_pareto(all_runs, summary)
    plot_metric_bars(summary)
    plot_utilization_profiles(profiles)
    write_markdown_summary(
        summary, cross_checks, fingerprints, lambdas
    )

    print("\n" + "=" * 88)
    print("COMPARISON COMPLETE")
    print("=" * 88)
    print(f"  Fresh runs:        {len(fresh)}")
    print(f"  Total comparison:  {len(all_runs)} rows")
    print(
        "  All fresh feasible:"
        f"{'yes' if metadata['feasibility']['all_fresh_feasible'] else 'no'}"
    )
    print(
        "  Cross-checks pass: "
        f"{'yes' if metadata['cross_checks']['all_pass'] else 'no'}"
    )
    print(f"  Output:            {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
