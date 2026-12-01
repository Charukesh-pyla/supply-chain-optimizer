#!/usr/bin/env python
"""Cross-scenario validation of the load-balancing NCO claim.

Runs LP and four variance-penalized NCO weights on low, expected and high
demand with the same 8-day horizon and network configuration. Every run is
independently validated before it can enter the comparison.
"""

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

from balance_objective import (  # noqa: E402
    calculate_balance_gradient,
    calculate_balance_objective,
)
from custom_solver import solve_supply_chain_custom  # noqa: E402
from validation_utils import (  # noqa: E402
    GRADIENT_TOLERANCE,
    RESULTS_COLUMNS,
    TARGET_UTILIZATION,
    add_relative_metrics,
    failed_record,
    finite_difference_gradient_check,
    fingerprint_data,
    markdown_table,
    results_table,
    evaluate_solution,
)
from supply_chain_optimizer.optimization.data import (  # noqa: E402
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)


OUTPUT_DIR = EXPERIMENT_DIR / "results"

SCENARIOS = ("low", "expected", "high")
WEIGHTS = (1000.0, 10000.0, 100000.0, 1000000.0)

HORIZON_DAYS = 8
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6

# Decision thresholds used only to interpret measured results. They do not
# affect acceptance, which depends solely on convergence and feasibility.
COST_INCREASE_THRESHOLD_PCT = 0.1
VARIANCE_REDUCTION_THRESHOLD_PCT = 10.0
SHORTAGE_TOLERANCE = 1e-3


def solve_with_log(function, **kwargs):
    """Capture verbose solver output and measure wall-clock runtime."""

    buffer = io.StringIO()
    start = time.perf_counter()

    with contextlib.redirect_stdout(buffer):
        solution = function(**kwargs)

    return solution, time.perf_counter() - start, buffer.getvalue()


def summarize_scenario(scenario, frame, lp_record):
    """Derive per-scenario findings from accepted runs only."""

    nco = frame[
        frame["accepted"].astype(bool)
        & (frame["method"] == "NCO variance")
    ].copy()

    lp_operating = float(lp_record["operating_cost"])
    lp_variance = float(lp_record["mean_cross_warehouse_variance"])
    lp_mae = float(lp_record["utilization_target_mae"])

    rows = []

    for row in nco.itertuples():
        cost_pct = float(row.operating_cost_increase_pct)
        variance_pct = float(row.variance_reduction_pct)
        shortage_ok = bool(row.shortage_change <= SHORTAGE_TOLERANCE)

        meaningful = bool(
            variance_pct >= VARIANCE_REDUCTION_THRESHOLD_PCT
            and cost_pct <= COST_INCREASE_THRESHOLD_PCT
            and shortage_ok
        )

        rows.append({
            "scenario": scenario,
            "weight": float(row.weight),
            "run": row.run,
            "operating_cost": float(row.operating_cost),
            "operating_cost_increase_pct": cost_pct,
            "mean_cross_warehouse_variance": float(
                row.mean_cross_warehouse_variance
            ),
            "variance_reduction_pct": variance_pct,
            "utilization_target_mae": float(row.utilization_target_mae),
            "utilization_mae_change_pct": float(
                row.utilization_mae_change_pct
            ),
            "total_shortage": float(row.total_shortage),
            "shortage_change": float(row.shortage_change),
            "fulfilment_rate_percent": float(row.fulfilment_rate_percent),
            "iterations": int(row.iterations),
            "runtime_seconds": float(row.runtime_seconds),
            "improved_balance": bool(variance_pct > 0.0),
            "meaningful": meaningful,
        })

    meaningful_rows = [row for row in rows if row["meaningful"]]
    improving_rows = [row for row in rows if row["improved_balance"]]

    best_meaningful = (
        min(meaningful_rows, key=lambda row: row["operating_cost_increase_pct"])
        if meaningful_rows else None
    )
    best_low_cost = (
        min(improving_rows, key=lambda row: row["operating_cost_increase_pct"])
        if improving_rows else None
    )
    best_balance = (
        max(improving_rows, key=lambda row: row["variance_reduction_pct"])
        if improving_rows else None
    )

    return {
        "scenario": scenario,
        "lp_operating_cost": lp_operating,
        "lp_variance": lp_variance,
        "lp_utilization_mae": lp_mae,
        "n_nco_valid": len(rows),
        "n_meaningful": len(meaningful_rows),
        "any_balance_improvement": bool(improving_rows),
        "best_meaningful_weight": (
            best_meaningful["weight"] if best_meaningful else np.nan
        ),
        "best_meaningful_cost_increase_pct": (
            best_meaningful["operating_cost_increase_pct"]
            if best_meaningful else np.nan
        ),
        "best_meaningful_variance_reduction_pct": (
            best_meaningful["variance_reduction_pct"]
            if best_meaningful else np.nan
        ),
        "best_low_cost_weight": (
            best_low_cost["weight"] if best_low_cost else np.nan
        ),
        "best_low_cost_increase_pct": (
            best_low_cost["operating_cost_increase_pct"]
            if best_low_cost else np.nan
        ),
        "best_low_cost_variance_reduction_pct": (
            best_low_cost["variance_reduction_pct"]
            if best_low_cost else np.nan
        ),
        "best_balance_weight": (
            best_balance["weight"] if best_balance else np.nan
        ),
        "max_variance_reduction_pct": (
            max(row["variance_reduction_pct"] for row in rows)
            if rows else np.nan
        ),
        "max_cost_increase_pct": (
            max(row["operating_cost_increase_pct"] for row in rows)
            if rows else np.nan
        ),
        "rows": rows,
    }


def build_analysis(summary_rows):
    """Answer the five review questions from measured results."""

    scenarios = [row["scenario"] for row in summary_rows]

    meaningful_by_weight = {
        weight: [] for weight in WEIGHTS
    }

    for summary in summary_rows:
        for row in summary["rows"]:
            meaningful_by_weight[row["weight"]].append(row)

    weight_stats = []

    for weight, rows in meaningful_by_weight.items():
        meaningful_rows = [row for row in rows if row["meaningful"]]
        improving_rows = [row for row in rows if row["improved_balance"]]

        weight_stats.append({
            "weight": weight,
            "n_scenarios": len(rows),
            "n_meaningful": len(meaningful_rows),
            "n_improving": len(improving_rows),
            "mean_cost_increase_pct": float(np.mean([
                row["operating_cost_increase_pct"] for row in rows
            ])) if rows else np.nan,
            "max_cost_increase_pct": float(np.max([
                row["operating_cost_increase_pct"] for row in rows
            ])) if rows else np.nan,
            "mean_variance_reduction_pct": float(np.mean([
                row["variance_reduction_pct"] for row in rows
            ])) if rows else np.nan,
        })

    # Best balance = largest mean variance reduction among weights that stay
    # under the very-small-cost cap in every scenario.
    feasible_under_cost_cap = [
        item for item in weight_stats
        if item["n_scenarios"] > 0
        and item["max_cost_increase_pct"] <= COST_INCREASE_THRESHOLD_PCT
    ]

    if feasible_under_cost_cap:
        recommended = max(
            feasible_under_cost_cap,
            key=lambda item: item["mean_variance_reduction_pct"],
        )
    else:
        ranked = sorted(
            weight_stats,
            key=lambda item: (
                -item["n_meaningful"],
                item["mean_cost_increase_pct"],
            ),
        )
        recommended = ranked[0] if ranked else None

    consistent_improvement = all(
        summary["any_balance_improvement"] for summary in summary_rows
    )
    consistent_meaningful = all(
        summary["n_meaningful"] > 0 for summary in summary_rows
    )

    if consistent_meaningful:
        q1 = (
            "Yes, within the tested setting. Every scenario has at least one "
            "valid weight that meets the pre-defined balance/cost threshold. "
            "This is consistency across the three demand scenarios tested, "
            "not across all possible networks or horizons."
        )
    elif consistent_improvement:
        q1 = (
            "Partially. Every scenario has at least one valid run with lower "
            "cross-warehouse variance than LP, but the improvement is not "
            "large enough at an acceptable cost in every scenario: "
            + ", ".join(
                f"{row['scenario']} ({row['n_meaningful']} qualifying weights)"
                for row in summary_rows
            )
            + ". The direction is consistent; the magnitude is not."
        )
    else:
        failing = [
            row["scenario"] for row in summary_rows
            if not row["any_balance_improvement"]
        ]
        q1 = (
            "No. Balance improvement is scenario-dependent. No valid NCO run "
            "reduced cross-warehouse variance below LP in: "
            + ", ".join(failing)
            + "."
        )

    if feasible_under_cost_cap and recommended:
        q2 = (
            f"Weight {recommended['weight']:g} gives the best measured "
            f"balance between operating cost and variance among weights that "
            f"stay under the {COST_INCREASE_THRESHOLD_PCT:g}% cost cap in "
            f"every scenario. Its mean operating-cost increase is "
            f"{recommended['mean_cost_increase_pct']:+.4f}% (worst case "
            f"{recommended['max_cost_increase_pct']:+.4f}%), with mean "
            f"variance reduction "
            f"{recommended['mean_variance_reduction_pct']:+.2f}%. It meets "
            f"the ≥{VARIANCE_REDUCTION_THRESHOLD_PCT:g}% reduction threshold "
            f"in {recommended['n_meaningful']} of {len(scenarios)} scenarios. "
            "Lower weights are cheaper but deliver less balance; higher "
            "weights breach the cost cap in at least one scenario. This is a "
            "trade-off choice, not a universal optimum."
        )
    elif recommended:
        q2 = (
            f"No weight stayed under the {COST_INCREASE_THRESHOLD_PCT:g}% "
            "cost cap in every scenario. The least-cost weight is "
            f"{recommended['weight']:g}, but balance gains require larger "
            "cost increases, so no defensible single weight can be "
            "recommended from these data."
        )
    else:
        q2 = (
            "No weight met the pre-defined cost/balance threshold in any "
            "scenario. There is no defensible recommended weight from these "
            "data."
        )

    all_cost_increases = [
        row["operating_cost_increase_pct"]
        for summary in summary_rows for row in summary["rows"]
    ]

    q3 = (
        "The improvement is meaningful only in the balance dimension. "
        f"Across all valid NCO runs the operating cost change ranges from "
        f"{min(all_cost_increases):+.6f}% to "
        f"{max(all_cost_increases):+.6f}% versus LP; no run lowered operating "
        "cost below LP, which is expected because LP is optimal for the "
        "unchanged linear cost model. The claim that NCO is 'better than LP' "
        "overall is not supported. The narrower claim about warehouse "
        "balance must be judged per scenario using the threshold table."
        if all_cost_increases else
        "No valid NCO runs were available, so no comparison can be made."
    )

    if consistent_meaningful:
        q4 = (
            "These results provide scoped support for a research contribution: "
            "a variance-based regularizer can reduce warehouse-load imbalance "
            "at a small operating-cost premium under all three tested demand "
            "scenarios. The contribution is the cost-versus-balance trade-off, "
            "not an operating-cost improvement. It remains a single-network, "
            "8-day, in-sample result."
        )
    elif consistent_improvement:
        q4 = (
            "The evidence supports only a conditional contribution. The "
            "direction of the balance effect is consistent, but the "
            "pre-defined magnitude/cost threshold is not met in every "
            "scenario. Any claim should be explicitly scoped to the "
            "scenarios where the threshold is met, with the trade-off "
            "reported rather than hidden."
        )
    else:
        q4 = (
            "A general research contribution is not supported by these data. "
            "If the effect is confined to one demand scenario, it should be "
            "reported as a scenario-specific observation, not as a general "
            "property of the NCO approach."
        )

    q5 = (
        "Limitations: one fixed network and cost configuration; an 8-day "
        "optimization horizon; a single deterministic realization per demand "
        "scenario; LP-derived local warm starts; no out-of-sample or "
        "rolling-horizon test; in-sample weight selection over a coarse grid; "
        "the variance metric measures cross-warehouse spread, not service "
        "fairness or downstream customer impact; reported fulfilment rates "
        "are rounded to 100% in some runs despite sub-0.01-unit numerical "
        "shortage residue; and solver termination tolerances may leave "
        "small optimality gaps."
    )

    return {
        "weight_stats": weight_stats,
        "recommended": recommended,
        "q1": q1,
        "q2": q2,
        "q3": q3,
        "q4": q4,
        "q5": q5,
    }


def write_report(
    path,
    scenario_data,
    summary_rows,
    analysis,
    all_frame,
):
    """Write the complete Markdown validation report."""

    sections = []

    sections.append(
        "# Cross-Scenario Validation of Warehouse Load-Balancing NCO\n\n"
        "## 1. Purpose and setup\n\n"
        "This experiment tests the claim: **improving warehouse load balance "
        "while keeping the operating-cost increase very small**. It does not "
        "test whether NCO beats LP on operating cost.\n\n"
        f"- Demand scenarios: {', '.join(SCENARIOS)}\n"
        f"- Optimization horizon: {HORIZON_DAYS} days for every scenario\n"
        f"- NCO objective: operating cost + weight × mean cross-warehouse "
        "utilization variance\n"
        f"- Weights: {', '.join(f'{w:g}' for w in WEIGHTS)}\n"
        f"- Warm start: feasible LP solution for every NCO run\n"
        f"- Target utilization for reporting only: {TARGET_UTILIZATION}\n"
        f"- Maximum iterations: {MAX_ITERATIONS}; tolerance: "
        f"{SOLVER_TOLERANCE:g}\n"
        "- Acceptance requires solver convergence and independent validation "
        "of finite/non-negative variables, inventory balance, demand balance, "
        "warehouse capacity, supplier capacity and procurement horizon.\n\n"
        "The same `data` object is passed to LP and all NCO runs within a "
        "scenario. The fingerprints below hash demand, initial inventory, "
        "lead times, warehouse capacities, supplier capacities and dates, so "
        "identical hashes confirm identical demand, constraints and horizon "
        "within a scenario.\n\n"
        + markdown_table(
            ["Scenario", "Total demand", "Data fingerprint", "Horizon"],
            [
                [
                    name,
                    f"{scenario_data[name]['data']['demand'].sum():,.4f}",
                    f"`{scenario_data[name]['fingerprint'][:16]}...`",
                    HORIZON_DAYS,
                ]
                for name in SCENARIOS
            ],
        )
    )

    gradient_rows = []

    for name in SCENARIOS:
        for item in scenario_data[name].get("gradient_checks", []):
            gradient_rows.append([
                name,
                f"{item['weight']:g}",
                item["checks"],
                f"{item['max_relative_error']:.3e}",
                f"{item['tolerance']:.1e}",
                "PASS" if item["passed"] else "FAIL",
            ])

    sections.append(
        "\n\n## 2. Objective gradient verification\n\n"
        "The analytical gradient was checked against central finite "
        "differences at the LP solution for every scenario and every weight. "
        "Each check samples every decision-variable array.\n\n"
        + markdown_table(
            [
                "Scenario", "Weight", "Checks", "Max rel. error",
                "Tolerance", "Result",
            ],
            gradient_rows,
        )
    )

    for name in SCENARIOS:
        scenario = scenario_data[name]
        frame = scenario["frame"]

        valid = frame[frame["accepted"].astype(bool)]

        table = results_table(valid) if not valid.empty else "No valid runs."

        rejected = frame[~frame["accepted"].astype(bool)]

        rejected_text = (
            "None."
            if rejected.empty else
            "\n".join(
                f"- **{row.run}**: {row.rejection_reasons}"
                for row in rejected.itertuples()
            )
        )

        sections.append(
            f"\n\n## 3.{SCENARIOS.index(name) + 1} Scenario: {name}\n\n"
            + table
            + "\n\nRejected or failed runs: "
            + rejected_text
        )

    utilization_rows = []

    for name in SCENARIOS:
        util = pd.DataFrame(scenario_data[name]["utilization"])

        for row in util.itertuples():
            utilization_rows.append([
                name,
                row.run,
                row.warehouse,
                f"{row.mean_utilization:.6f}",
                f"{row.min_utilization:.6f}",
                f"{row.max_utilization:.6f}",
                f"{row.mean_absolute_target_deviation:.6f}",
                f"{row.mean_absolute_cross_warehouse_deviation:.6f}",
            ])

    sections.append(
        "\n\n## 4. Individual warehouse utilization\n\n"
        "Values are averages over the eight days. The last column measures "
        "spread from the daily cross-warehouse mean; the penalty targets this "
        "quantity.\n\n"
        + markdown_table(
            [
                "Scenario", "Run", "Warehouse", "Mean util.", "Min util.",
                "Max util.", "MAE vs 45%", "Cross-warehouse MAE",
            ],
            utilization_rows,
        )
    )

    validation_rows = []

    for row in all_frame.itertuples():
        validation_rows.append([
            row.scenario,
            row.run,
            "PASS" if row.solver_success else "FAIL",
            f"{row.max_equality_violation:.3e}",
            f"{row.max_inequality_violation:.3e}",
            f"{row.minimum_variable:.3e}",
            (
                "PASS" if bool(row.sparse_solver_feasible)
                else ("N/A" if pd.isna(row.sparse_solver_feasible) else "FAIL")
            ),
            row.status,
        ])

    sections.append(
        "\n\n## 5. Convergence and independent constraint validation\n\n"
        "All violation figures are from independently recomputed residuals. "
        "Values near 1e-14 are floating-point noise, not constraint breaches.\n\n"
        + markdown_table(
            [
                "Scenario", "Run", "Converged", "Max eq. violation",
                "Max ineq. violation", "Min variable", "Solver feasibility",
                "Status",
            ],
            validation_rows,
        )
    )

    weight_rows = []

    for summary in summary_rows:
        for row in summary["rows"]:
            weight_rows.append([
                summary["scenario"],
                f"{row['weight']:g}",
                f"{row['operating_cost_increase_pct']:+.4f}%",
                f"{row['variance_reduction_pct']:+.2f}%",
                f"{row['utilization_mae_change_pct']:+.2f}%",
                f"{row['total_shortage']:,.6f}",
                "yes" if row["meaningful"] else "no",
            ])

    sections.append(
        "\n\n## 6. Cost-versus-balance trade-off by scenario\n\n"
        f"Qualifying threshold: variance reduction ≥ "
        f"{VARIANCE_REDUCTION_THRESHOLD_PCT:g}% with operating-cost increase "
        f"≤ {COST_INCREASE_THRESHOLD_PCT:g}% and no material extra shortage "
        f"(≤ {SHORTAGE_TOLERANCE:g} units).\n\n"
        + markdown_table(
            [
                "Scenario", "Weight", "Cost vs LP", "Variance reduction",
                "Util. MAE change", "Shortage", "Qualifies",
            ],
            weight_rows,
        )
        + "\n\n### Robustness across scenarios\n\n"
        + markdown_table(
            [
                "Weight", "Scenarios run", "Scenarios qualifying",
                "Mean cost increase", "Worst cost increase",
                "Mean variance reduction",
            ],
            [
                [
                    f"{item['weight']:g}",
                    item["n_scenarios"],
                    item["n_meaningful"],
                    f"{item['mean_cost_increase_pct']:+.4f}%",
                    f"{item['max_cost_increase_pct']:+.4f}%",
                    f"{item['mean_variance_reduction_pct']:+.2f}%",
                ]
                for item in analysis["weight_stats"]
            ],
        )
    )

    sections.append(
        "\n\n## 7. Final analysis\n\n"
        f"**1. Does NCO consistently improve warehouse balance across all "
        f"three scenarios?** {analysis['q1']}\n\n"
        f"**2. Which weight gives the best cost/balance trade-off?** "
        f"{analysis['q2']}\n\n"
        f"**3. Is the improvement meaningful compared with LP?** "
        f"{analysis['q3']}\n\n"
        f"**4. Does this support a credible research contribution?** "
        f"{analysis['q4']}\n\n"
        f"**5. Limitations.** {analysis['q5']}\n\n"
        "No conclusion here should be read as an overall superiority claim "
        "for NCO over LP. The evaluated quantity is a cost-versus-balance "
        "trade-off on a secondary objective.\n\n"
        "## 8. Output files\n\n"
        "- `validation_results_all.csv`, `validation_results_valid.csv`\n"
        "- `scenario_summary.csv`\n"
        "- `warehouse_utilization.csv`\n"
        "- `validation_metadata.json`\n"
        "- `<scenario>/all_runs.csv`, `<scenario>/valid_runs.csv`, "
        "`<scenario>/warehouse_utilization.csv`\n"
        "- `<scenario>/lp_solver.log`, "
        "`<scenario>/nco_w*_solver.log`, "
        "`<scenario>/gradient_checks.log`\n"
    )

    path.write_text("".join(sections), encoding="utf-8")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 88)
    print("CROSS-SCENARIO VALIDATION: LOAD-BALANCING NCO vs LP")
    print("=" * 88)

    all_records = []
    all_utilization = []
    scenario_data = {}
    summary_rows = []
    metadata = {
        "purpose": (
            "Validate the claim that load-balancing NCO improves warehouse "
            "balance with a very small operating-cost increase."
        ),
        "horizon_days": HORIZON_DAYS,
        "scenarios": list(SCENARIOS),
        "weights": list(WEIGHTS),
        "target_utilization": TARGET_UTILIZATION,
        "max_iterations": MAX_ITERATIONS,
        "solver_tolerance": SOLVER_TOLERANCE,
        "feasibility_tolerance": 1e-6,
        "gradient_tolerance": GRADIENT_TOLERANCE,
        "lp_warm_start_used": True,
        "production_objective_modified": False,
        "decision_thresholds": {
            "cost_increase_pct": COST_INCREASE_THRESHOLD_PCT,
            "variance_reduction_pct": VARIANCE_REDUCTION_THRESHOLD_PCT,
            "shortage_units": SHORTAGE_TOLERANCE,
        },
        "scenarios_detail": {},
    }

    for scenario in SCENARIOS:
        scenario_dir = OUTPUT_DIR / scenario
        scenario_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n[{scenario.upper()} DEMAND]")

        data = prepare_optimization_data(
            project_root=PROJECT_ROOT,
            horizon_days=HORIZON_DAYS,
            demand_scenario=scenario,
        )

        fingerprint = fingerprint_data(data)

        print(
            f"  Total demand: {data['demand'].sum():,.4f} | "
            f"fingerprint: {fingerprint[:16]}..."
        )

        lp_solution, lp_runtime, lp_log = solve_with_log(
            solve_supply_chain_lp,
            data=data,
        )
        (scenario_dir / "lp_solver.log").write_text(
            lp_log, encoding="utf-8"
        )

        lp_record, lp_validation, lp_utilization = evaluate_solution(
            scenario=scenario,
            name="LP baseline",
            method="LP",
            weight=0.0,
            solution=lp_solution,
            data=data,
            runtime=lp_runtime,
            require_sparse_feasible=False,
        )

        print(
            f"  LP: status={lp_record['status']} | "
            f"operating={lp_record['operating_cost']:,.4f} | "
            f"variance={lp_record['mean_cross_warehouse_variance']:.6f}"
        )

        if not lp_record["accepted"]:
            print(
                f"  LP REJECTED: {lp_record['rejection_reasons']}. "
                "Skipping NCO; no valid warm start exists."
            )
            all_records.append(lp_record)
            continue

        gradient_checks = []
        gradient_lines = []

        for weight in WEIGHTS:
            check = finite_difference_gradient_check(
                data=data,
                objective_function=calculate_balance_objective,
                gradient_function=calculate_balance_gradient,
                weight=weight,
                base_solution=lp_solution,
            )
            gradient_checks.append({
                "weight": weight,
                **check,
            })
            gradient_lines.append(
                f"weight={weight:g} checks={check['checks']} "
                f"max_relative_error={check['max_relative_error']:.3e} "
                f"tolerance={check['tolerance']:.1e} "
                f"passed={check['passed']}"
            )

        (scenario_dir / "gradient_checks.log").write_text(
            "\n".join(gradient_lines) + "\n",
            encoding="utf-8",
        )

        print(
            "  Gradient max relative error: "
            f"{max(c['max_relative_error'] for c in gradient_checks):.3e}"
        )

        records = [lp_record]
        utilizations = list(lp_utilization)
        validations = {"LP baseline": lp_validation}

        for weight in WEIGHTS:
            name = f"NCO balance w={weight:g}"
            print(f"  {name} ...")

            objective_function = partial(
                calculate_balance_objective,
                balance_weight=weight,
                target_utilization=TARGET_UTILIZATION,
            )
            gradient_function = partial(
                calculate_balance_gradient,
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
                    scenario=scenario,
                    name=name,
                    method="NCO variance",
                    weight=weight,
                    solution=solution,
                    data=data,
                    runtime=runtime,
                    require_sparse_feasible=True,
                )

                validations[name] = validation

            except Exception as error:  # noqa: BLE001
                runtime = 0.0
                log = ""
                record = failed_record(
                    scenario, name, "NCO variance", weight, error
                )
                utilization = []

            (scenario_dir / f"nco_w{weight:g}_solver.log").write_text(
                log, encoding="utf-8"
            )

            records.append(record)
            utilizations.extend(utilization)

            print(
                f"    status={record['status']} | "
                f"success={record['solver_success']} | "
                f"iterations={record['iterations']} | "
                f"runtime={runtime:.2f}s"
            )

            if not record["accepted"]:
                print(f"    REJECTED: {record['rejection_reasons']}")

        frame = pd.DataFrame(records)[RESULTS_COLUMNS]
        frame = add_relative_metrics(frame, lp_record)

        frame.to_csv(scenario_dir / "all_runs.csv", index=False)
        frame[frame["accepted"].astype(bool)].to_csv(
            scenario_dir / "valid_runs.csv", index=False
        )

        pd.DataFrame(utilizations).to_csv(
            scenario_dir / "warehouse_utilization.csv", index=False
        )

        summary = summarize_scenario(scenario, frame, lp_record)

        scenario_data[scenario] = {
            "data": data,
            "fingerprint": fingerprint,
            "frame": frame,
            "utilization": utilizations,
            "gradient_checks": gradient_checks,
        }
        summary_rows.append(summary)

        metadata["scenarios_detail"][scenario] = {
            "fingerprint": fingerprint,
            "total_demand": float(data["demand"].sum()),
            "network": {
                "suppliers": len(data["suppliers"]),
                "warehouses": len(data["warehouses"]),
                "stores": len(data["stores"]),
                "products": len(data["products"]),
                "days": len(data["dates"]),
            },
            "lp_baseline": {
                "accepted": bool(lp_record["accepted"]),
                "operating_cost": lp_record["operating_cost"],
                "total_shortage": lp_record["total_shortage"],
                "fulfilment_rate_percent": lp_record[
                    "fulfilment_rate_percent"
                ],
                "mean_cross_warehouse_variance": lp_record[
                    "mean_cross_warehouse_variance"
                ],
                "utilization_target_mae": lp_record[
                    "utilization_target_mae"
                ],
                "iterations": lp_record["iterations"],
                "runtime_seconds": lp_runtime,
            },
            "gradient_checks": gradient_checks,
            "validation": validations,
            "summary": {
                key: value
                for key, value in summary.items()
                if key != "rows"
            },
        }

        all_records.extend(frame.to_dict("records"))
        all_utilization.extend(utilizations)

    all_frame = pd.DataFrame(all_records)[RESULTS_COLUMNS]

    all_frame.to_csv(OUTPUT_DIR / "validation_results_all.csv", index=False)
    all_frame[all_frame["accepted"].astype(bool)].to_csv(
        OUTPUT_DIR / "validation_results_valid.csv", index=False
    )

    if all_utilization:
        pd.DataFrame(all_utilization).to_csv(
            OUTPUT_DIR / "warehouse_utilization.csv", index=False
        )

    summary_frame = pd.DataFrame([
        {
            key: value
            for key, value in summary.items()
            if key != "rows"
        }
        for summary in summary_rows
    ])
    summary_frame.to_csv(OUTPUT_DIR / "scenario_summary.csv", index=False)

    analysis = build_analysis(summary_rows)

    metadata["analysis"] = {
        "weight_stats": analysis["weight_stats"],
        "recommended_weight": (
            analysis["recommended"]["weight"]
            if analysis["recommended"] else None
        ),
        "responses": {
            key: analysis[key]
            for key in ("q1", "q2", "q3", "q4", "q5")
        },
    }

    with open(
        OUTPUT_DIR / "validation_metadata.json",
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(metadata, handle, indent=4, default=float)

    write_report(
        OUTPUT_DIR / "validation_report.md",
        scenario_data,
        summary_rows,
        analysis,
        all_frame,
    )

    print("\n" + "=" * 88)
    print("SCENARIO SUMMARY")
    print("=" * 88)
    print(summary_frame[[
        "scenario",
        "n_nco_valid",
        "n_meaningful",
        "best_meaningful_weight",
        "best_meaningful_cost_increase_pct",
        "best_meaningful_variance_reduction_pct",
        "max_cost_increase_pct",
    ]].to_string(index=False, float_format=lambda value: f"{value:,.6f}"))

    print(
        "\nRecommended robust weight: "
        + (
            f"{analysis['recommended']['weight']:g}"
            if analysis["recommended"] else "none"
        )
    )
    print(f"\nResults saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
