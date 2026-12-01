#!/usr/bin/env python
"""Build the standalone quartic research report from experiment outputs.

All numerical tables are read from ``artifacts/quartic_study/`` and from the
separate 39-run convex Pareto benchmark.  No experimental value is typed
manually into the report.

Run from the repository root:

    python experiments/quartic_study/build_report.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]

OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "quartic_study"
REPORT_PATH = PROJECT_ROOT / "reports" / "non_convex_optimization_report.md"
AUTHORITATIVE_RESULTS = (
    PROJECT_ROOT
    / "experiments"
    / "nco_pareto_analysis"
    / "results"
    / "raw_results"
    / "raw_results.csv"
)
SELECTED_SOLUTIONS = (
    PROJECT_ROOT
    / "artifacts"
    / "final_experiment_validation"
    / "selected_solutions_comparison.csv"
)


SCENARIO_ORDER = {"low": 0, "expected": 1, "high": 2}


def fmt(value, digits=6, scientific=False):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)

    if np.isnan(numeric):
        return "n/a"

    if scientific:
        return f"{numeric:.{digits}e}"

    return f"{numeric:,.{digits}f}"


def markdown_table(headers, rows):
    header_line = "| " + " | ".join(headers) + " |"
    separator = "|" + "|".join(["---"] * len(headers)) + "|"
    body = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator] + body)


def load_outputs():
    required = {
        "all_runs": "quartic_all_runs.csv",
        "summary": "quartic_summary.csv",
        "diagnostics": "solver_diagnostics.csv",
        "comparison": "three_model_comparison.csv",
        "metadata": "experiment_metadata.json",
        "cross_checks": "cross_checks.csv",
    }

    loaded = {}

    for key, filename in required.items():
        path = OUTPUT_DIR / filename

        if not path.exists():
            raise FileNotFoundError(
                f"Missing quartic study output: {path}. Run "
                "python experiments/quartic_study/run_quartic_study.py first."
            )

        if filename.endswith(".json"):
            loaded[key] = json.loads(path.read_text(encoding="utf-8"))
        else:
            loaded[key] = pd.read_csv(path)

    return loaded


def build_scenario_table(metadata):
    rows = []

    for scenario in ("low", "expected", "high"):
        record = metadata["scenarios"][scenario]
        rows.append([
            scenario,
            f"`{record['demand_column']}`",
            fmt(record["total_demand"], 6),
            f"`{record['fingerprint'][:16]}...`",
        ])

    return markdown_table(
        ["Scenario", "Demand column", "Total demand", "Fingerprint"],
        rows,
    )


def build_weight_grid_table(all_runs, weights):
    rows = []

    for weight in weights:
        subset = all_runs[np.isclose(all_runs["quartic_weight"], weight)]
        accepted = subset[
            subset["accepted"].fillna(False).astype(bool)
        ]
        feasible = subset[
            subset["feasible"].fillna(False).astype(bool)
        ]
        converged = subset[
            subset["converged"].fillna(False).astype(bool)
        ]

        rows.append([
            f"{weight:g}",
            len(subset),
            len(feasible),
            len(converged),
            len(accepted),
            fmt(accepted["operating_cost"].mean(), 3),
            fmt(accepted["utilization_target_mae"].mean(), 6),
        ])

    return markdown_table(
        [
            "Weight",
            "Runs",
            "Feasible",
            "Converged",
            "Accepted",
            "Mean accepted operating cost",
            "Mean accepted target MAE",
        ],
        rows,
    )


def build_initialization_table(all_runs, smallest_weight):
    subset = all_runs[
        np.isclose(all_runs["quartic_weight"], smallest_weight)
    ].copy()
    subset["_scenario_order"] = subset["scenario"].map(SCENARIO_ORDER)
    subset = subset.sort_values(
        ["_scenario_order", "initialization"]
    )

    rows = []

    for row in subset.itertuples():
        rows.append([
            row.scenario,
            row.initialization_label,
            "yes" if row.init_feasible else "no",
            fmt(row.init_total_objective, 3),
        ])

    return markdown_table(
        [
            "Scenario",
            "Initialization",
            "Feasible before optimization",
            f"Initial objective at weight {smallest_weight:g}",
        ],
        rows,
    )


def build_summary_table(summary):
    rows = []

    for row in summary.itertuples():
        rows.append([
            row.scenario,
            f"{row.quartic_weight:g}",
            row.run_count,
            row.feasible_count,
            row.converged_count,
            row.accepted_count,
            row.best_initialization,
            fmt(row.operating_cost, 3),
            fmt(row.total_objective, 3),
            fmt(row.utilization_target_mae, 6),
            fmt(row.mean_cross_warehouse_variance, 6, scientific=True),
        ])

    return markdown_table(
        [
            "Scenario",
            "Weight",
            "Runs",
            "Feasible",
            "Converged",
            "Accepted",
            "Best init",
            "Operating cost",
            "Total objective",
            "Target MAE",
            "Variance",
        ],
        rows,
    )


def build_initialization_comparison(all_runs):
    rows = []
    weights = sorted(all_runs["quartic_weight"].dropna().unique())

    for scenario in ("low", "expected", "high"):
        for weight in weights:
            subset = all_runs[
                (all_runs["scenario"] == scenario)
                & np.isclose(all_runs["quartic_weight"], weight)
            ]
            lp = subset[
                subset["initialization"] == "lp_warm_start"
            ]
            greedy = subset[
                subset["initialization"] == "greedy_feasible"
            ]

            lp_objective = (
                float(lp.iloc[0]["total_objective"])
                if len(lp) and pd.notna(lp.iloc[0]["total_objective"])
                else np.nan
            )
            greedy_objective = (
                float(greedy.iloc[0]["total_objective"])
                if len(greedy)
                and pd.notna(greedy.iloc[0]["total_objective"])
                else np.nan
            )

            gap = (
                abs(lp_objective - greedy_objective)
                if np.isfinite(lp_objective)
                and np.isfinite(greedy_objective)
                else np.nan
            )

            lp_accepted = (
                bool(lp.iloc[0]["accepted"])
                if len(lp) and pd.notna(lp.iloc[0]["accepted"])
                else False
            )
            greedy_accepted = (
                bool(greedy.iloc[0]["accepted"])
                if len(greedy)
                and pd.notna(greedy.iloc[0]["accepted"])
                else False
            )

            rows.append([
                scenario,
                f"{weight:g}",
                fmt(lp_objective, 3),
                fmt(greedy_objective, 3),
                fmt(gap, 3, scientific=True),
                "yes" if lp_accepted else "no",
                "yes" if greedy_accepted else "no",
            ])

    return markdown_table(
        [
            "Scenario",
            "Weight",
            "LP-start total objective",
            "Greedy-start total objective",
            "Absolute gap",
            "LP start accepted",
            "Greedy start accepted",
        ],
        rows,
    )


def build_selected_comparison(comparison):
    selected_labels = {
        "LP baseline",
        "Convex variance (criterion E)",
        "Quartic selected (lowest target deviation among accepted runs)",
    }

    frame = comparison[
        comparison["selection"].isin(selected_labels)
    ].copy()
    frame["_scenario_order"] = frame["scenario"].map(SCENARIO_ORDER)
    frame["_model_order"] = frame["model"].map(
        {"LP": 0, "Variance": 1, "Quartic": 2}
    )
    frame = frame.sort_values(
        ["_scenario_order", "_model_order"]
    )

    lp_cost = {
        row.scenario: float(row.operating_cost)
        for row in frame[frame["model"] == "LP"].itertuples()
    }

    rows = []

    for row in frame.itertuples():
        baseline = lp_cost.get(row.scenario, np.nan)
        cost_change = (
            (row.operating_cost - baseline) / baseline * 100.0
            if baseline and np.isfinite(baseline)
            else np.nan
        )

        weight = (
            f"{row.quartic_weight:g}"
            if row.model == "Quartic"
            else ""
        )

        rows.append([
            row.scenario,
            row.model,
            weight,
            fmt(row.operating_cost, 3),
            fmt(cost_change, 6) + "%",
            fmt(row.fulfilment_rate_percent, 6),
            fmt(row.mean_warehouse_utilization, 6),
            fmt(
                row.mean_cross_warehouse_variance,
                6,
                scientific=True,
            ),
            fmt(row.utilization_target_mae, 6),
            "yes" if bool(row.feasible) else "no",
            "yes" if bool(row.converged) else "no",
        ])

    return markdown_table(
        [
            "Scenario",
            "Model",
            "Weight",
            "Operating cost",
            "Cost vs LP",
            "Fulfilment %",
            "Mean utilization",
            "Variance",
            "Target MAE",
            "Feasible",
            "Converged",
        ],
        rows,
    )


def build_weight_comparison(comparison):
    frame = comparison[
        comparison["selection"]
        == "Quartic weight grid (best init per weight)"
    ].copy()
    frame["_scenario_order"] = frame["scenario"].map(SCENARIO_ORDER)
    frame = frame.sort_values(["_scenario_order", "quartic_weight"])

    rows = []

    for row in frame.itertuples():
        rows.append([
            row.scenario,
            f"{row.quartic_weight:g}",
            row.initialization,
            fmt(row.operating_cost, 3),
            fmt(row.fulfilment_rate_percent, 6),
            fmt(row.mean_warehouse_utilization, 6),
            fmt(
                row.mean_cross_warehouse_variance,
                6,
                scientific=True,
            ),
            fmt(row.utilization_target_mae, 6),
            fmt(row.max_target_deviation, 6),
            "yes" if bool(row.feasible) else "no",
            "yes" if bool(row.converged) else "no",
        ])

    return markdown_table(
        [
            "Scenario",
            "Weight",
            "Best init",
            "Operating cost",
            "Fulfilment %",
            "Mean utilization",
            "Variance",
            "Target MAE",
            "Max target deviation",
            "Feasible",
            "Converged",
        ],
        rows,
    )


def build_diagnostics_summary(diagnostics):
    rows = []
    weights = sorted(diagnostics["quartic_weight"].dropna().unique())

    for scenario in ("low", "expected", "high"):
        for weight in weights:
            subset = diagnostics[
                (diagnostics["scenario"] == scenario)
                & np.isclose(diagnostics["quartic_weight"], weight)
            ]

            if not len(subset):
                continue

            rows.append([
                scenario,
                f"{weight:g}",
                len(subset),
                int(subset["solver_success"].fillna(False).sum()),
                int(subset["feasible"].fillna(False).sum()),
                int(subset["converged"].fillna(False).sum()),
                int(subset["accepted"].fillna(False).sum()),
                fmt(
                    subset["first_order_optimality_residual"].max(),
                    6,
                    scientific=True,
                ),
                fmt(
                    subset["max_equality_violation"].max(),
                    6,
                    scientific=True,
                ),
                fmt(
                    subset["max_inequality_violation"].max(),
                    6,
                    scientific=True,
                ),
            ])

    return markdown_table(
        [
            "Scenario",
            "Weight",
            "Runs",
            "Solver success",
            "Feasible",
            "Converged",
            "Accepted",
            "Max independent residual",
            "Max equality violation",
            "Max inequality violation",
        ],
        rows,
    )


def build_unaccepted_table(diagnostics):
    frame = diagnostics[
        ~diagnostics["accepted"].fillna(False).astype(bool)
    ].copy()
    frame["_scenario_order"] = frame["scenario"].map(SCENARIO_ORDER)
    frame = frame.sort_values(
        ["_scenario_order", "quartic_weight", "initialization"]
    )

    rows = []

    for row in frame.itertuples():
        rows.append([
            row.scenario,
            f"{row.quartic_weight:g}",
            row.initialization,
            row.solver_status,
            "yes" if bool(row.feasible) else "no",
            "yes" if bool(row.converged) else "no",
            fmt(
                row.first_order_optimality_residual,
                6,
                scientific=True,
            ),
            row.rejection_reasons,
        ])

    if not rows:
        return "_No failed or unconverged quartic runs._"

    return markdown_table(
        [
            "Scenario",
            "Weight",
            "Initialization",
            "Solver termination",
            "Feasible",
            "Converged",
            "Independent residual",
            "Reason",
        ],
        rows,
    )


def build_pareto_benchmark():
    authoritative = pd.read_csv(AUTHORITATIVE_RESULTS)
    selected = pd.read_csv(SELECTED_SOLUTIONS)
    criterion_e = selected[selected["selection_code"] == "E"]

    rows = []

    for scenario in ("low", "expected", "high"):
        lp = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "LP")
        ].iloc[0]
        selected_row = criterion_e[
            criterion_e["scenario"] == scenario
        ].iloc[0]
        variance = authoritative[
            (authoritative["scenario"] == scenario)
            & (authoritative["method"] == "NCO")
            & np.isclose(
                authoritative["lambda_value"],
                selected_row["lambda_value"],
            )
        ].iloc[0]

        rows.append([
            scenario,
            fmt(lp["operating_cost"], 3),
            f"{selected_row['lambda_value']:g}",
            fmt(variance["operating_cost"], 3),
            fmt(
                variance["mean_cross_warehouse_variance"],
                6,
                scientific=True,
            ),
        ])

    lambda_values = sorted(
        authoritative[
            authoritative["method"] == "NCO"
        ]["lambda_value"].unique()
    )

    table = markdown_table(
        [
            "Scenario",
            "LP operating cost",
            "Selected lambda (criterion E)",
            "Variance operating cost",
            "Variance at selected lambda",
        ],
        rows,
    )

    counts = authoritative["method"].value_counts().to_dict()

    return (
        table,
        f"{counts.get('LP', 0)} LP baselines and "
        f"{counts.get('NCO', 0)} convex variance runs",
        f"{len(lambda_values)} lambdas "
        f"({', '.join(f'{value:g}' for value in lambda_values)})",
    )


def build_report():
    outputs = load_outputs()
    all_runs = outputs["all_runs"]
    summary = outputs["summary"]
    diagnostics = outputs["diagnostics"]
    comparison = outputs["comparison"]
    metadata = outputs["metadata"]
    cross_checks = outputs["cross_checks"]

    weights = [float(value) for value in metadata["weight_grid"]]
    smallest_weight = min(weights)

    feasible = all_runs["feasible"].fillna(False).astype(bool)
    converged = all_runs["converged"].fillna(False).astype(bool)
    accepted = all_runs["accepted"].fillna(False).astype(bool)

    max_eq = float(all_runs["max_equality_violation"].max())
    max_ineq = float(all_runs["max_inequality_violation"].max())
    min_var = float(all_runs["minimum_variable"].min())
    max_beyond = float(
        all_runs["max_procurement_beyond_horizon"].max()
    )

    gtol_but_unconverged = diagnostics[
        diagnostics["solver_status"].astype(str).str.contains(
            "gtol", case=False, na=False
        )
        & ~diagnostics["converged"].fillna(False).astype(bool)
    ]

    failed = diagnostics[
        ~diagnostics["solver_success"].fillna(False).astype(bool)
    ]

    initialization_gaps = []

    for _, group in all_runs.groupby(
        ["scenario", "quartic_weight"]
    ):
        lp_group = group[
            group["initialization"] == "lp_warm_start"
        ]
        greedy_group = group[
            group["initialization"] == "greedy_feasible"
        ]

        if not len(lp_group) or not len(greedy_group):
            continue

        lp_objective = lp_group.iloc[0]["total_objective"]
        greedy_objective = greedy_group.iloc[0]["total_objective"]

        if pd.notna(lp_objective) and pd.notna(greedy_objective):
            initialization_gaps.append(
                abs(float(lp_objective) - float(greedy_objective))
            )

    max_initialization_gap = (
        max(initialization_gaps)
        if initialization_gaps
        else float("nan")
    )

    pareto_table, pareto_counts, pareto_lambdas = (
        build_pareto_benchmark()
    )

    lines = [
        "# Non-Convex Optimization for Multi-Warehouse Supply Chain "
        "Management",
        "",
        "**Primary NCO experiment:** multi-weight quartic "
        "target-utilization study  ",
        "**Artifacts:** `artifacts/quartic_study/`  ",
        "**Source script:** `experiments/quartic_study/"
        "run_quartic_study.py`  ",
        "**Report generator:** `experiments/quartic_study/"
        "build_report.py`  ",
        "**Separate convex benchmark:** the 39-run Pareto experiment in "
        "`experiments/nco_pareto_analysis/`  ",
        "**Reproducibility:** `reports/reproducibility_guide.md`",
        "",
        "> All numerical tables below are generated from the CSV/JSON "
        "artifacts. The quartic model is solved with a local non-convex "
        "solver. No result in this report is a global-optimality claim.",
        "",
        "## 1. Introduction and motivation",
        "",
        "Multi-warehouse supply chains must trade off operating cost "
        "against how intensively each warehouse is used. Three models are "
        "studied on identical inputs:",
        "",
        "1. **Linear programming (LP):** minimises operating cost with no "
        "utilization regularizer and provides the cost benchmark.",
        "2. **Convex variance model:** adds "
        "`lambda * mean_t Var_w(utilization[w, t])` and encourages "
        "warehouses to share utilization evenly.",
        "3. **Quartic model:** adds "
        "`w * sum_{w,t} (utilization[w, t]^2 - tau^2)^2` with target "
        "`tau = 0.45`. It penalizes deviation from an absolute "
        "utilization level rather than imbalance between warehouses.",
        "",
        "The quartic objective is the central NCO contribution because it "
        "is genuinely non-convex. The convex variance model is retained as "
        "a separately labeled benchmark. The existing 39-run convex Pareto "
        "experiment is preserved unchanged and is not mixed with the "
        "quartic weight sweep.",
        "",
        "## 2. Mathematical formulation",
        "",
        "The decision variables are procurement `q[s,w,p,t]`, shipments "
        "`x[w,r,p,t]`, warehouse inventory `I[w,p,t]`, and shortage "
        "`s[r,p,t]` over an 8-day horizon.",
        "",
        "The operating cost is",
        "",
        "\\[",
        "C(q,x,I,s) = \\text{procurement} + \\text{inbound transport} + "
        "\\text{outbound transport} + \\text{holding} + \\text{shortage}.",
        "\\]",
        "",
        "The constraints are unchanged from the production model:",
        "",
        "- Inventory balance: "
        "`I[w,p,t] = I[w,p,t-1] + arrivals[w,p,t] - sum_r x[w,r,p,t]`.",
        "- Demand balance: "
        "`sum_w x[w,r,p,t] + s[r,p,t] = demand[t,r,p]`.",
        "- Warehouse capacity: "
        "`sum_p I[w,p,t] <= capacity[w]`.",
        "- Supplier daily capacity: "
        "`sum_{w,p} q[s,w,p,t] <= supplier_capacity[s]`.",
        "- Non-negativity of all decision variables.",
        "- Procurement that cannot arrive within the horizon is fixed to "
        "zero.",
        "",
        "Warehouse utilization is",
        "",
        "\\[",
        "u_{w,t} = \\frac{\\sum_p I_{w,p,t}}{\\text{capacity}_w}.",
        "\\]",
        "",
        "The quartic regularizer and the quartic objective are",
        "",
        "\\[",
        "R(u) = (u^2 - \\tau^2)^2, \\qquad \\tau = 0.45,",
        "\\]",
        "",
        "\\[",
        "J_w(q,x,I,s) = C(q,x,I,s) + w \\sum_{w,t} "
        "R(u_{w,t}).",
        "\\]",
        "",
        "The convex variance benchmark instead uses",
        "",
        "\\[",
        "J_\\lambda = C(q,x,I,s) + \\lambda \\, \\text{mean}_t "
        "\\text{Var}_w(u_{w,t}).",
        "\\]",
        "",
        "## 3. Non-convexity derivation",
        "",
        "The first and second derivatives of the quartic penalty are",
        "",
        "\\[",
        "R'(u) = 4u(u^2 - \\tau^2),",
        "\\]",
        "",
        "\\[",
        "R''(u) = 12u^2 - 4\\tau^2.",
        "\\]",
        "",
        "`R''(u) < 0` when",
        "",
        "\\[",
        "0 \\leq u < \\frac{\\tau}{\\sqrt{3}}.",
        "\\]",
        "",
        f"For `tau = {metadata['target_utilization']}`, the non-convex "
        f"interval ends at approximately "
        f"`{metadata['nonconvex_interval_end']:.6f}`. The Hessian of the "
        "sum of quartic terms is indefinite on that interval, so the "
        "quartic objective is genuinely non-convex over part of the "
        "feasible utilization domain. By contrast, the variance penalty is "
        "convex for `lambda >= 0` because it is a sum of squared "
        "deviations from a daily mean.",
        "",
        "## 4. Experimental setup and datasets",
        "",
        "The experiment uses the project's bundled M5-derived demand "
        "forecasts and synthetic network parameters (3 suppliers, 3 "
        "warehouses, 4 stores, 8 products, 8-day horizon). The network "
        "parameters are synthetic assumptions, not real Walmart data.",
        "",
        build_scenario_table(metadata),
        "",
        "All three models use the same scenario inputs. The input "
        "fingerprints match the existing 39-run experiment, and the fresh "
        "LP and selected-variance solves reproduce the saved 39-run values "
        f"(`cross-checks all pass: "
        f"{metadata['cross_checks']['all_pass']}`).",
        "",
        "## 5. Demand scenarios and weight selection",
        "",
        "The three demand scenarios are low, expected, and high. The "
        "quartic weight grid is",
        "",
        f"`{', '.join(f'{value:g}' for value in weights)}`.",
        "",
        metadata["weight_grid_rationale"],
        "",
        "The grid is applied to every scenario and to both starting "
        "points. The observed aggregate behavior is:",
        "",
        build_weight_grid_table(all_runs, weights),
        "",
        "## 6. Initialization strategies",
        "",
        "Every quartic solve is repeated from two independently constructed "
        "feasible starting points:",
        "",
        "- **LP warm start:** the LP optimum, which is feasible for the "
        "shared constraints.",
        "- **Greedy feasible start:** built by `create_initial_solution`, "
        "which orders nothing, ships from initial inventory, and records "
        "shortage for unmet demand. It satisfies inventory balance, demand "
        "balance, warehouse capacity, and supplier capacity before "
        "optimization. It is not a copy of the LP solution.",
        "",
        build_initialization_table(all_runs, smallest_weight),
        "",
        "## 7. Solver and convergence criteria",
        "",
        f"- Solver: SciPy `trust-constr` with a BFGS Hessian "
        f"approximation, `gtol = xtol = {metadata['solver_gtol']}`, and "
        f"`maxiter = {metadata['max_iterations']}`.",
        f"- Feasibility tolerance: `{metadata['feasibility_tolerance']}` "
        "for equality residuals, inequality residuals, and non-negativity.",
        f"- Independent first-order optimality threshold: "
        f"`{metadata['optimality_tolerance']}`. The residual is computed "
        "by projecting the objective gradient onto the null space of the "
        "active constraint Jacobian.",
        f"- Active-set tolerance for the optimality check: "
        f"`{metadata['active_set_tolerance']}`.",
        "",
        "A run is **feasible** only when every independent constraint "
        "check passes. A run is **converged** only when the solver reports "
        "success and the independent first-order residual is within the "
        "documented threshold. A feasible but unconverged run is not "
        "reported as converged. Failed and unconverged runs are preserved.",
        "",
        "## 8. Multi-weight experiment results",
        "",
        "The table reports, for each scenario and weight, the counts of "
        "feasible, converged, and accepted runs and the best accepted run's "
        "metrics. The best run is the accepted run with the lowest total "
        "objective; if no run is accepted, the best feasible run is used.",
        "",
        build_summary_table(summary),
        "",
        "## 9. Multiple-initialization comparison",
        "",
        "The two starting points are compared below by total objective. "
        "Different local solutions are possible because the quartic "
        "objective is non-convex.",
        "",
        build_initialization_comparison(all_runs),
        "",
        f"Across all scenario-weight combinations, the largest observed "
        f"absolute objective gap between the two starts is "
        f"`{fmt(max_initialization_gap, 6, scientific=True)}`. "
        "Acceptance can differ between starts when one start reaches a "
        "feasible and converged local solution and the other does not.",
        "",
        "## 10. LP, convex variance, and quartic comparison",
        "",
        "The selected quartic row is the accepted run with the lowest mean "
        "absolute deviation from the 0.45 target. It is a selection from "
        "tested runs, not a global optimum.",
        "",
        build_selected_comparison(comparison),
        "",
        "The convex variance model minimizes differences in utilization "
        "between warehouses; the quartic model penalizes deviations from "
        "the absolute 0.45 target. They therefore reward different "
        "outcomes. The LP model minimizes operating cost and is the cost "
        "benchmark. The results do not establish that the quartic model is "
        "superior to the variance model or to LP; the appropriate "
        "conclusion depends on whether the decision maker values "
        "target-level utilization, cross-warehouse balance, or operating "
        "cost.",
        "",
        "The full quartic weight comparison is:",
        "",
        build_weight_comparison(comparison),
        "",
        "## 11. Solver convergence and feasibility analysis",
        "",
        f"Across all {len(all_runs)} quartic runs, {int(feasible.sum())} "
        f"were feasible, {int(converged.sum())} were converged, and "
        f"{int(accepted.sum())} were accepted. The maximum equality "
        f"violation was `{max_eq:.6e}`, the maximum inequality violation "
        f"was `{max_ineq:.6e}`, the minimum decision variable was "
        f"`{min_var:.6e}`, and the maximum procurement beyond the horizon "
        f"was `{max_beyond:.6e}`.",
        "",
        build_diagnostics_summary(diagnostics),
        "",
        f"There were {len(failed)} runs where the solver did not report "
        f"success. There were {len(gtol_but_unconverged)} runs where the "
        "solver reported a `gtol` termination but the independent "
        "first-order residual exceeded the documented threshold. Those "
        "runs are reported as feasible-but-unconverged when their "
        "constraint checks pass, and they are not counted as converged.",
        "",
        "Failed or unconverged runs:",
        "",
        build_unaccepted_table(diagnostics),
        "",
        "## 12. Limitations",
        "",
        "- The quartic objective is non-convex. The solver returns local "
        "solutions; no global optimality is claimed.",
        "- The study uses one 8-day horizon and synthetic network "
        "parameters.",
        "- The weight grid is documented and justified but finite. "
        "Behavior at untested weights is not claimed.",
        "- Two starting points are used per scenario and weight. More "
        "starts could find different local solutions.",
        "- The convex variance model is represented in the three-model "
        "comparison by the criterion-E lambda from the existing 39-run "
        "experiment; the full variance grid is preserved in the separate "
        "benchmark.",
        "- The independent optimality check is a first-order stationarity "
        "residual. It is not a second-order or global certificate.",
        "",
        "## 13. Conclusion",
        "",
        "The quartic model is a genuinely non-convex target-utilization "
        "objective: its second derivative is negative below "
        f"`tau/sqrt(3) = {metadata['nonconvex_interval_end']:.6f}`. The "
        "multi-weight experiment shows how the quartic weight changes "
        "operating cost, target deviation, and cross-warehouse variance. "
        "The convex variance model remains a useful warehouse-balancing "
        "benchmark, and LP remains the operating-cost benchmark. The "
        "results support a trade-off interpretation, not a claim that the "
        "quartic model is universally better.",
        "",
        "## 14. Separate 39-run convex Pareto benchmark",
        "",
        "The existing convex Pareto experiment is preserved unchanged as a "
        "separate benchmark. It contains "
        f"{pareto_counts} over {pareto_lambdas}. It is a convex variance "
        "study and is not a quartic weight sweep.",
        "",
        pareto_table,
        "",
        "## 15. Reproducibility",
        "",
        "Run the quartic study, rebuild this report, and verify the "
        "project:",
        "",
        "```bash",
        "python experiments/quartic_study/run_quartic_study.py",
        "python experiments/quartic_study/build_report.py",
        "python -m pytest tests -q",
        "python -m compileall -q src experiments scripts tests app.py",
        "```",
        "",
        "Outputs are written to `artifacts/quartic_study/`. The full "
        "project reproducibility notes, including the ETL command and the "
        "Windows Hadoop prerequisite, are in "
        "`reports/reproducibility_guide.md`.",
        "",
        "## Appendix: cross-checks against the saved 39-run results",
        "",
        markdown_table(
            [
                "Scenario",
                "Check",
                "Saved run",
                "Operating-cost delta",
                "Variance delta",
                "Pass",
            ],
            [
                [
                    row["scenario"],
                    row["comparison"],
                    f"`{row['saved_run']}`",
                    f"{row['operating_cost_delta']:.3e}",
                    f"{row['variance_delta']:.3e}",
                    "yes" if bool(row["pass"]) else "no",
                ]
                for _, row in cross_checks.iterrows()
            ],
        ),
        "",
    ]

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {REPORT_PATH}")


if __name__ == "__main__":
    build_report()
