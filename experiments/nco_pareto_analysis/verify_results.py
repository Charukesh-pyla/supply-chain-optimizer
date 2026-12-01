#!/usr/bin/env python
"""Independent audit of the Pareto experiment outputs.

This script intentionally does not import the experiment's analysis code.
It reads the written CSVs and recomputes the key formulas and Pareto flags
from scratch.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


EXPERIMENT_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EXPERIMENT_DIR / "results"
RAW_DIR = RESULTS_DIR / "raw_results"
TABLE_DIR = RESULTS_DIR / "tables"
PLOT_DIR = RESULTS_DIR / "plots"


def check(condition, message, failures):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {message}")
    if not condition:
        failures.append(message)


def dominates(candidate, target, cost_tol, var_tol):
    no_worse = (
        candidate["operating_cost"] <= target["operating_cost"] + cost_tol
        and candidate["mean_cross_warehouse_variance"]
        <= target["mean_cross_warehouse_variance"] + var_tol
    )
    strict = (
        candidate["operating_cost"] < target["operating_cost"] - cost_tol
        or candidate["mean_cross_warehouse_variance"]
        < target["mean_cross_warehouse_variance"] - var_tol
    )
    return bool(no_worse and strict)


def recompute_pareto(valid, nco_only=False):
    result = {}

    for scenario, group in valid.groupby("scenario"):
        records = [
            row
            for row in group.to_dict("records")
            if (not nco_only) or row["method"] == "NCO"
        ]

        for record in records:
            cost_tol = 1e-9 * max(1.0, abs(record["operating_cost"]))
            var_tol = 1e-12 * max(
                1.0, abs(record["mean_cross_warehouse_variance"])
            )

            dominated = any(
                other is not record
                and dominates(other, record, cost_tol, var_tol)
                for other in records
            )

            result[(scenario, record["run"])] = not dominated

    return result


def main():
    failures = []

    raw = pd.read_csv(RAW_DIR / "raw_results.csv")
    valid = pd.read_csv(RAW_DIR / "valid_results.csv")
    rejected = pd.read_csv(RAW_DIR / "rejected_runs.csv")
    daily = pd.read_csv(RAW_DIR / "warehouse_utilization_daily.csv")
    warehouse = pd.read_csv(TABLE_DIR / "warehouse_utilization.csv")
    pareto_optimal = pd.read_csv(TABLE_DIR / "pareto_optimal.csv")

    check(len(raw) == 39, "39 raw runs are present", failures)
    check(len(valid) == 39, "39 accepted/valid runs are present", failures)
    check(len(rejected) == 0, "no rejected or failed runs", failures)
    check(
        bool(raw["accepted"].all()) and bool(raw["solver_success"].all()),
        "all runs accepted and all solvers converged",
        failures,
    )
    check(
        (raw.groupby("scenario").size() == 13).all(),
        "each scenario has 1 LP + 12 NCO runs",
        failures,
    )
    check(
        (
            valid[valid["method"] == "NCO"]
            .groupby("scenario")["lambda_value"]
            .nunique()
            == 12
        ).all(),
        "each scenario has all 12 distinct lambdas",
        failures,
    )

    check(
        float(raw["max_equality_violation"].max()) <= 1e-6,
        "equality-constraint violations <= 1e-6",
        failures,
    )
    check(
        float(raw["max_inequality_violation"].max()) <= 1e-6,
        "inequality-constraint violations <= 1e-6",
        failures,
    )
    check(
        float(raw["minimum_variable"].min()) >= -1e-6,
        "all decision variables non-negative within 1e-6",
        failures,
    )
    check(
        float(raw["max_procurement_beyond_horizon"].max()) <= 1e-6,
        "no procurement beyond the planning horizon",
        failures,
    )

    component_sum = valid[
        [
            "procurement_cost",
            "inbound_transport_cost",
            "outbound_transport_cost",
            "holding_cost",
            "shortage_cost",
        ]
    ].sum(axis=1)
    component_error = float(
        np.max(np.abs(component_sum - valid["operating_cost"]))
    )
    check(
        component_error <= 1e-8,
        f"operating cost equals component sum (max error {component_error:.2e})",
        failures,
    )

    objective_error = float(
        np.max(
            np.abs(
                valid.loc[valid["method"] == "NCO", "objective_value"]
                - (
                    valid.loc[valid["method"] == "NCO", "operating_cost"]
                    + valid.loc[
                        valid["method"] == "NCO", "regularization_penalty"
                    ]
                )
            )
        )
    )
    check(
        objective_error <= 1e-8,
        f"NCO objective = operating cost + penalty (max error {objective_error:.2e})",
        failures,
    )

    daily_variance = (
        daily.groupby(["scenario", "run", "day"])["utilization"]
        .var(ddof=0)
        .groupby(["scenario", "run"])
        .agg(["mean", "max"])
        .reset_index()
        .rename(
            columns={
                "mean": "recomputed_mean_variance",
                "max": "recomputed_max_variance",
            }
        )
    )
    variance_check = valid.merge(
        daily_variance, on=["scenario", "run"], how="left"
    )
    mean_var_error = float(
        np.max(
            np.abs(
                variance_check["recomputed_mean_variance"]
                - variance_check["mean_cross_warehouse_variance"]
            )
        )
    )
    max_var_error = float(
        np.max(
            np.abs(
                variance_check["recomputed_max_variance"]
                - variance_check["max_cross_warehouse_variance"]
            )
        )
    )
    check(
        mean_var_error <= 1e-12,
        f"mean variance recomputed from daily utilization (max error {mean_var_error:.2e})",
        failures,
    )
    check(
        max_var_error <= 1e-12,
        f"max variance recomputed from daily utilization (max error {max_var_error:.2e})",
        failures,
    )

    warehouse_mean = (
        daily.groupby(["scenario", "run", "warehouse"])["utilization"]
        .mean()
        .rename("recomputed_mean")
        .reset_index()
    )
    warehouse_check = warehouse.merge(
        warehouse_mean, on=["scenario", "run", "warehouse"], how="left"
    )
    warehouse_error = float(
        np.max(
            np.abs(
                warehouse_check["recomputed_mean"]
                - warehouse_check["mean_utilization"]
            )
        )
    )
    check(
        warehouse_error <= 1e-12,
        f"warehouse mean utilization recomputed (max error {warehouse_error:.2e})",
        failures,
    )

    lp = (
        valid[valid["method"] == "LP"][
            [
                "scenario",
                "operating_cost",
                "mean_cross_warehouse_variance",
            ]
        ]
        .rename(
            columns={
                "operating_cost": "lp_cost",
                "mean_cross_warehouse_variance": "lp_variance",
            }
        )
    )
    relative = valid.merge(lp, on="scenario", how="left")

    cost_pct = (
        (relative["operating_cost"] - relative["lp_cost"])
        / relative["lp_cost"]
        * 100.0
    )
    variance_pct = (
        (relative["lp_variance"] - relative["mean_cross_warehouse_variance"])
        / relative["lp_variance"]
        * 100.0
    )

    cost_pct_error = float(
        np.max(np.abs(cost_pct - relative["operating_cost_increase_pct"]))
    )
    variance_pct_error = float(
        np.max(
            np.abs(variance_pct - relative["variance_reduction_pct"])
        )
    )
    check(
        cost_pct_error <= 1e-8,
        f"operating-cost increase formula recomputed (max error {cost_pct_error:.2e})",
        failures,
    )
    check(
        variance_pct_error <= 1e-8,
        f"variance-reduction formula recomputed (max error {variance_pct_error:.2e})",
        failures,
    )

    combined = recompute_pareto(valid, nco_only=False)
    nco_frontier = recompute_pareto(valid, nco_only=True)

    combined_mismatches = 0
    nco_mismatches = 0

    for row in valid.itertuples():
        key = (row.scenario, row.run)

        if bool(row.pareto_optimal) != combined[key]:
            combined_mismatches += 1

        if row.method == "NCO" and bool(row.pareto_nco_only) != nco_frontier[key]:
            nco_mismatches += 1

    check(
        combined_mismatches == 0,
        "combined Pareto flags independently reproduced",
        failures,
    )
    check(
        nco_mismatches == 0,
        "NCO-only Pareto flags independently reproduced",
        failures,
    )

    expected_frontier = set(
        zip(
            valid.loc[valid["pareto_optimal"], "scenario"],
            valid.loc[valid["pareto_optimal"], "run"],
        )
    )
    written_frontier = set(
        zip(pareto_optimal["scenario"], pareto_optimal["run"])
    )
    check(
        expected_frontier == written_frontier,
        "pareto_optimal.csv equals the recomputed frontier",
        failures,
    )

    plot_files = sorted(PLOT_DIR.glob("*.png"))
    nonempty_plots = all(path.stat().st_size > 10_000 for path in plot_files)
    check(len(plot_files) == 10, "10 requested PNG plots exist", failures)
    check(nonempty_plots, "all PNG plots are non-empty", failures)

    print("\nAUDIT SUMMARY")
    print(f"  Raw runs:              {len(raw)}")
    print(f"  Valid runs:            {len(valid)}")
    print(f"  Rejected/failed runs:  {len(rejected)}")
    print(f"  Pareto-optimal points: {len(pareto_optimal)}")
    print(f"  Failures:              {len(failures)}")

    if failures:
        print("\nFAILED CHECKS:")
        for failure in failures:
            print(f"  - {failure}")
        return 1

    print("\nAll independent checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
