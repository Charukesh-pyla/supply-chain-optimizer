#!/usr/bin/env python
"""Bounded additional experiments for the final NCO project audit.

This script adds two clearly separated experiments. It never overwrites the
original deterministic low/expected/high Pareto results.

1. Demand robustness
   The three deterministic demand scenarios are perturbed with mean-zero
   residuals bootstrapped from the empirical LightGBM validation residuals.
   Four reproducible realizations per scenario are solved over the full
   lambda grid. This tests whether the cost/balance trade-off survives
   demand noise.

2. Alternative network validation
   The expected-demand 8-day problem is re-solved under three controlled
   synthetic network variants (warehouse capacity up, warehouse capacity
   down, supplier capacity down). This is a sensitivity test on one
   constructed network, not evidence of real-world generalization.

All outputs are written under experiments/final_validation/results/.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
PARETO_DIR = PROJECT_ROOT / "experiments" / "nco_pareto_analysis"

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PARETO_DIR))
sys.path.insert(0, str(EXPERIMENT_DIR))

from analysis import (  # noqa: E402
    assign_pareto_flags,
    knee_point,
    select_best_configurations,
)
from pareto_objective import (  # noqa: E402
    calculate_balance_gradient,
    calculate_balance_objective,
)
from pareto_solver import solve_pareto_nco  # noqa: E402
from validation_utils import (  # noqa: E402
    FEASIBILITY_TOLERANCE,
    TARGET_UTILIZATION,
    add_relative_metrics,
    evaluate_solution,
    failed_record,
    fingerprint_data,
)
from supply_chain_optimizer.optimization.data import (  # noqa: E402
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (  # noqa: E402
    solve_supply_chain_lp,
)

RESULTS_DIR = EXPERIMENT_DIR / "results"
ROBUSTNESS_DIR = RESULTS_DIR / "robustness"
NETWORK_DIR = RESULTS_DIR / "network_variants"

SCENARIOS = ("low", "expected", "high")
LAMBDAS = (
    100.0,
    500.0,
    1_000.0,
    2_500.0,
    5_000.0,
    10_000.0,
    25_000.0,
    50_000.0,
    100_000.0,
    250_000.0,
    500_000.0,
    1_000_000.0,
)

HORIZON_DAYS = 8
MAX_ITERATIONS = 1000
SOLVER_TOLERANCE = 1e-6
REALIZATIONS_PER_SCENARIO = 4
ROBUSTNESS_SEED_BASE = 20261201


def create_directories() -> None:
    for path in (RESULTS_DIR, ROBUSTNESS_DIR, NETWORK_DIR):
        path.mkdir(parents=True, exist_ok=True)


def lambda_name(value: float) -> str:
    return f"{float(value):,.0f}".replace(",", "")


def load_validation_residuals() -> np.ndarray:
    """Empirical LightGBM residuals from the 28-day validation window."""

    path = PROJECT_ROOT / "artifacts" / "forecasting" / "validation_predictions.csv"

    if path.exists():
        frame = pd.read_csv(path)
        residuals = (
            frame["actual"].astype(float) - frame["lightgbm"].astype(float)
        ).to_numpy()
    else:
        residuals_path = (
            PROJECT_ROOT / "artifacts" / "forecasting" / "validation_residuals.csv"
        )
        residuals = pd.read_csv(residuals_path)["residual"].to_numpy(dtype=float)

    residuals = residuals[np.isfinite(residuals)]

    if residuals.size == 0:
        raise RuntimeError("No finite validation residuals available")

    # Mean-zero residuals preserve the deterministic scenario demand level.
    return residuals - residuals.mean()


def perturb_data(data, residuals, seed: int):
    """Return a copy of ``data`` with bootstrap-perturbed demand."""

    rng = np.random.default_rng(seed)
    base = np.asarray(data["demand"], dtype=float)
    draws = rng.choice(residuals, size=base.shape, replace=True)
    perturbed = np.maximum(base + draws, 0.0)

    new_data = dict(data)
    new_data["demand"] = perturbed
    new_data["perturbation_seed"] = int(seed)
    new_data["base_total_demand"] = float(base.sum())
    new_data["perturbed_total_demand"] = float(perturbed.sum())
    return new_data


def solve_grid(data, label: str, scenario: str, lambdas=LAMBDAS):
    """Solve the LP baseline and every lambda, with independent validation."""

    records = []
    lp_solution = solve_supply_chain_lp(data)
    lp_runtime = 0.0

    started = time.perf_counter()
    lp_record, _, _, _ = evaluate_solution(
        scenario,
        f"{label}_LP",
        "LP",
        0.0,
        lp_solution,
        data,
        lp_runtime,
        require_solver_feasible=False,
    )
    lp_record["runtime_seconds"] = time.perf_counter() - started
    records.append(lp_record)

    for lam in lambdas:
        name = f"{label}_NCO_lambda_{lambda_name(lam)}"
        objective = lambda q, x, inv, u, d, _lam=lam: calculate_balance_objective(
            q, x, inv, u, d, balance_weight=_lam
        )
        gradient = lambda q, x, inv, u, d, _lam=lam: calculate_balance_gradient(
            q, x, inv, u, d, balance_weight=_lam
        )

        started = time.perf_counter()

        try:
            solution = solve_pareto_nco(
                data=data,
                objective_function=objective,
                gradient_function=gradient,
                max_iterations=MAX_ITERATIONS,
                tolerance=SOLVER_TOLERANCE,
                initial_solution=lp_solution,
            )
            runtime = time.perf_counter() - started
            record, _, _, _ = evaluate_solution(
                scenario,
                name,
                "NCO",
                lam,
                solution,
                data,
                runtime,
                require_solver_feasible=True,
            )
        except Exception as error:  # noqa: BLE001 - record, never hide failures
            record = failed_record(scenario, name, "NCO", lam, error)
            record["runtime_seconds"] = time.perf_counter() - started

        records.append(record)

    frame = pd.DataFrame(records)
    frame = add_relative_metrics(frame, lp_record)
    frame = assign_pareto_flags(frame)
    return frame


def selections_for(frame, label: str):
    """A/B/E selections plus the deterministic knee criterion."""

    best = select_best_configurations(frame)
    best.insert(0, "experiment", label)

    # Criterion E is already the knee; recompute independently for reporting.
    frontier = frame[
        frame["scenario"].notna()
        & frame["accepted"].astype(bool)
        & frame["pareto_optimal"].astype(bool)
    ]
    knee = knee_point(frontier)
    knee_run = knee["run"] if knee is not None else "none"
    best["independently_recomputed_knee_run"] = knee_run
    return best


def run_robustness(residuals):
    print("=" * 88)
    print("DEMAND ROBUSTNESS EXPERIMENT")
    print("=" * 88)

    all_frames = []
    selection_frames = []
    demand_rows = []
    realization_meta = []

    for scenario in SCENARIOS:
        base_data = prepare_optimization_data(
            PROJECT_ROOT,
            horizon_days=HORIZON_DAYS,
            demand_scenario=scenario,
        )
        base_total = float(np.sum(base_data["demand"]))

        for realization in range(REALIZATIONS_PER_SCENARIO):
            seed = ROBUSTNESS_SEED_BASE + (
                SCENARIOS.index(scenario) * 100 + realization
            )
            data = perturb_data(base_data, residuals, seed)
            label = f"robust_{scenario}_r{realization}"

            print(
                f"[{scenario} r{realization}] base={base_total:,.2f} "
                f"perturbed={data['perturbed_total_demand']:,.2f} seed={seed}"
            )

            frame = solve_grid(data, label, scenario)
            frame["realization"] = realization
            frame["perturbation_seed"] = seed
            frame["base_total_demand"] = base_total
            frame["perturbed_total_demand"] = data["perturbed_total_demand"]
            all_frames.append(frame)

            selection_frames.append(selections_for(frame, label))

            realization_meta.append({
                "scenario": scenario,
                "realization": realization,
                "seed": seed,
                "base_total_demand": base_total,
                "perturbed_total_demand": data["perturbed_total_demand"],
                "demand_fingerprint": fingerprint_data(data),
                "n_valid": int(frame["accepted"].astype(bool).sum()),
                "n_runs": int(len(frame)),
            })

            demand = data["demand"]
            for t in range(demand.shape[0]):
                for r_idx in range(demand.shape[1]):
                    for p_idx in range(demand.shape[2]):
                        demand_rows.append({
                            "scenario": scenario,
                            "realization": realization,
                            "seed": seed,
                            "day": t + 1,
                            "store": data["stores"][r_idx],
                            "product": data["products"][p_idx],
                            "base_demand": float(base_data["demand"][t, r_idx, p_idx]),
                            "perturbed_demand": float(demand[t, r_idx, p_idx]),
                        })

    results = pd.concat(all_frames, ignore_index=True)
    selections = pd.concat(selection_frames, ignore_index=True)

    results.to_csv(ROBUSTNESS_DIR / "robustness_results.csv", index=False)
    selections.to_csv(ROBUSTNESS_DIR / "robustness_selections.csv", index=False)
    pd.DataFrame(demand_rows).to_csv(
        ROBUSTNESS_DIR / "demand_realizations.csv", index=False
    )

    return results, selections, realization_meta


def run_network_variants():
    print("=" * 88)
    print("ALTERNATIVE NETWORK VALIDATION")
    print("=" * 88)

    base_data = prepare_optimization_data(
        PROJECT_ROOT,
        horizon_days=HORIZON_DAYS,
        demand_scenario="expected",
    )

    variants = {
        "warehouse_capacity_up_1p25": ("warehouse", 1.25),
        "warehouse_capacity_down_0p80": ("warehouse", 0.80),
        "supplier_capacity_down_0p75": ("supplier", 0.75),
    }

    all_frames = []
    selection_frames = []
    variant_meta = []

    for name, (kind, multiplier) in variants.items():
        data = dict(base_data)
        data["demand"] = np.asarray(base_data["demand"], dtype=float).copy()

        if kind == "warehouse":
            data["warehouse_capacities"] = (
                np.asarray(base_data["warehouse_capacities"], dtype=float)
                * multiplier
            )
            changed = {
                warehouse: float(capacity)
                for warehouse, capacity in zip(
                    data["warehouses"], data["warehouse_capacities"]
                )
            }
        else:
            data["supplier_daily_capacity"] = (
                np.asarray(base_data["supplier_daily_capacity"], dtype=float)
                * multiplier
            )
            changed = {
                supplier: float(capacity)
                for supplier, capacity in zip(
                    data["suppliers"], data["supplier_daily_capacity"]
                )
            }

        print(f"[{name}] multiplier={multiplier} changed={changed}")

        frame = solve_grid(data, f"network_{name}", "expected")
        frame["network_variant"] = name
        frame["changed_parameter"] = kind
        frame["capacity_multiplier"] = multiplier
        all_frames.append(frame)
        selection_frames.append(selections_for(frame, name))

        variant_meta.append({
            "variant": name,
            "changed_parameter": kind,
            "capacity_multiplier": multiplier,
            "changed_values": changed,
            "n_valid": int(frame["accepted"].astype(bool).sum()),
            "n_runs": int(len(frame)),
        })

    results = pd.concat(all_frames, ignore_index=True)
    selections = pd.concat(selection_frames, ignore_index=True)

    results.to_csv(NETWORK_DIR / "network_variant_results.csv", index=False)
    selections.to_csv(
        NETWORK_DIR / "network_variant_selections.csv", index=False
    )

    return results, selections, variant_meta


def write_metadata(realization_meta, variant_meta, residuals):
    metadata = {
        "experiment": "final_validation_additional_experiments",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "horizon_days": HORIZON_DAYS,
        "solver": "SciPy trust-constr, BFGS Hessian, sparse linear constraints",
        "lp_solver": "SciPy HiGHS",
        "solver_tolerance": SOLVER_TOLERANCE,
        "feasibility_tolerance": FEASIBILITY_TOLERANCE,
        "max_iterations": MAX_ITERATIONS,
        "target_utilization": TARGET_UTILIZATION,
        "lambdas": [float(value) for value in LAMBDAS],
        "robustness": {
            "design": (
                "Mean-zero bootstrap of empirical LightGBM validation residuals "
                "added to each deterministic scenario demand cell, clipped at zero."
            ),
            "realizations_per_scenario": REALIZATIONS_PER_SCENARIO,
            "seed_base": ROBUSTNESS_SEED_BASE,
            "residual_count": int(len(residuals)),
            "residual_std": float(np.std(residuals, ddof=1)),
            "realizations": realization_meta,
        },
        "network_variants": {
            "design": (
                "Controlled capacity multipliers on the expected-demand 8-day "
                "problem; one constructed network, not real-world validation."
            ),
            "variants": variant_meta,
        },
    }

    (RESULTS_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )


def main():
    create_directories()
    started = time.perf_counter()
    residuals = load_validation_residuals()

    print(
        f"Validation residuals: n={len(residuals)}, "
        f"std={np.std(residuals, ddof=1):.6f}, "
        f"mean={np.mean(residuals):.9f}"
    )

    robustness_results, robustness_selections, realization_meta = run_robustness(
        residuals
    )
    network_results, network_selections, variant_meta = run_network_variants()

    write_metadata(realization_meta, variant_meta, residuals)

    summary = {
        "robustness_runs": int(len(robustness_results)),
        "robustness_valid": int(robustness_results["accepted"].astype(bool).sum()),
        "robustness_invalid": int(
            (~robustness_results["accepted"].astype(bool)).sum()
        ),
        "network_runs": int(len(network_results)),
        "network_valid": int(network_results["accepted"].astype(bool).sum()),
        "network_invalid": int(
            (~network_results["accepted"].astype(bool)).sum()
        ),
        "runtime_seconds": time.perf_counter() - started,
    }

    (RESULTS_DIR / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 88)
    print("ADDITIONAL EXPERIMENTS COMPLETE")
    print("=" * 88)
    for key, value in summary.items():
        print(f"  {key}: {value}")
    print(f"  results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
