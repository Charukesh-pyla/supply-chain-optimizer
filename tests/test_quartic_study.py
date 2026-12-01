"""Regression tests for the multi-weight quartic study.

Run with:

    python -m pytest tests -q

The tests cover the quartic math, the independent feasibility and optimality
checks, feasible initialization generation, failed-run recording, aggregation,
CSV output, and dashboard data loading.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "nco_pareto_analysis"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments" / "quartic_study"))

from supply_chain_optimizer.optimization.data import (  # noqa: E402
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
    is_nonconvex,
    nonconvex_interval_end,
    quartic_penalty,
    quartic_penalty_derivative,
    quartic_penalty_second_derivative,
    quartic_penalty_sum,
)
from supply_chain_optimizer.optimization.quartic_study import (  # noqa: E402
    INITIALIZATIONS,
    QUARTIC_ALL_RUNS_COLUMNS,
    QUARTIC_SUMMARY_COLUMNS,
    SCENARIOS,
    SOLVER_DIAGNOSTICS_COLUMNS,
    TARGET_UTILIZATION,
    THREE_MODEL_COMPARISON_COLUMNS,
    WEIGHT_GRID,
    available_weights,
    build_weight_grid,
    filter_quartic_runs,
    first_order_optimality_residual,
    load_quartic_study,
    summarize_quartic_runs,
    validate_weight_grid,
)
from supply_chain_optimizer.optimization.solver import (  # noqa: E402
    create_initial_solution,
)
from validation_utils import validate_solution  # noqa: E402

import run_quartic_study as rq  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return prepare_optimization_data(
        PROJECT_ROOT, horizon_days=8, demand_scenario="expected"
    )


@pytest.fixture(scope="module")
def lp_solution(data):
    return solve_supply_chain_lp(data)


@pytest.fixture(scope="module")
def greedy_solution(data):
    procurement, shipments, inventory, shortage = (
        create_initial_solution(data)
    )
    return {
        "procurement": procurement,
        "shipments": shipments,
        "inventory": inventory,
        "shortage": shortage,
    }


def test_quartic_penalty_value_and_zero_at_target():
    assert quartic_penalty(TARGET_UTILIZATION) == pytest.approx(0.0)
    assert quartic_penalty(0.0) == pytest.approx(
        TARGET_UTILIZATION**4
    )
    assert quartic_penalty_sum(np.array([0.0, TARGET_UTILIZATION])) == (
        pytest.approx(TARGET_UTILIZATION**4)
    )


def test_quartic_derivatives_match_finite_differences():
    points = np.linspace(0.0, 1.0, 21)
    epsilon = 1e-7

    numerical_first = (
        quartic_penalty(points + epsilon)
        - quartic_penalty(points - epsilon)
    ) / (2.0 * epsilon)
    analytical_first = quartic_penalty_derivative(points)

    numerical_second = (
        quartic_penalty_derivative(points + epsilon)
        - quartic_penalty_derivative(points - epsilon)
    ) / (2.0 * epsilon)
    analytical_second = quartic_penalty_second_derivative(points)

    assert np.allclose(
        analytical_first, numerical_first, rtol=1e-6, atol=1e-6
    )
    assert np.allclose(
        analytical_second, numerical_second, rtol=1e-6, atol=1e-6
    )


def test_nonconvexity_interval():
    interval_end = nonconvex_interval_end(TARGET_UTILIZATION)

    assert interval_end == pytest.approx(
        TARGET_UTILIZATION / np.sqrt(3.0)
    )
    assert interval_end == pytest.approx(0.2598076, abs=1e-6)

    assert is_nonconvex(0.0)
    assert is_nonconvex(0.2)
    assert not is_nonconvex(0.3)
    assert not is_nonconvex(TARGET_UTILIZATION)

    assert quartic_penalty_second_derivative(0.0) < 0
    assert quartic_penalty_second_derivative(0.2) < 0
    assert quartic_penalty_second_derivative(0.3) > 0


def test_weight_grid_is_documented_and_validated():
    grid = build_weight_grid()

    assert grid == tuple(float(value) for value in WEIGHT_GRID)
    assert len(grid) > 1
    assert validate_weight_grid(grid) == grid

    with pytest.raises(ValueError):
        validate_weight_grid(())

    with pytest.raises(ValueError):
        validate_weight_grid((1.0, -1.0))

    with pytest.raises(ValueError):
        validate_weight_grid((10.0, 1.0))

    with pytest.raises(ValueError):
        validate_weight_grid((1.0, 1.0))


def test_production_objective_uses_the_quartic_penalty(
    data, lp_solution
):
    weight = 1000.0
    components = calculate_objective(
        lp_solution["procurement"],
        lp_solution["shipments"],
        lp_solution["inventory"],
        lp_solution["shortage"],
        data,
        nonconvex_weight=weight,
        target_utilization=TARGET_UTILIZATION,
    )

    utilization = (
        np.asarray(lp_solution["inventory"], dtype=float).sum(axis=1)
        / np.asarray(data["warehouse_capacities"], dtype=float)[:, None]
    )

    assert components["nonconvex_regularizer"] == pytest.approx(
        quartic_penalty_sum(utilization, TARGET_UTILIZATION)
    )
    assert components["weighted_nonconvex_cost"] == pytest.approx(
        weight * quartic_penalty_sum(utilization, TARGET_UTILIZATION)
    )


def test_greedy_initialization_is_feasible_and_independent(
    data, greedy_solution, lp_solution
):
    validation = validate_solution(greedy_solution, data)

    assert validation["overall_pass"]
    assert validation["max_equality_violation"] <= 1e-6
    assert validation["max_inequality_violation"] <= 1e-6

    assert np.sum(greedy_solution["procurement"]) == pytest.approx(0.0)
    assert np.sum(greedy_solution["shipments"]) > 0.0

    # The greedy start must not be a copy of the LP solution.
    assert not np.allclose(
        greedy_solution["inventory"], lp_solution["inventory"]
    )
    assert not np.allclose(
        greedy_solution["shipments"], lp_solution["shipments"]
    )


def test_feasibility_validation_detects_a_violation(
    data, greedy_solution
):
    broken = {
        key: np.asarray(value, dtype=float).copy()
        for key, value in greedy_solution.items()
    }

    # Destroy the demand balance in one store-product-day.
    broken["shipments"][0, 0, 0, 0] += 1000.0

    validation = validate_solution(broken, data)

    assert not validation["overall_pass"]
    assert validation["max_equality_violation"] > 1e-6


def test_first_order_optimality_residual_on_lp(data, lp_solution):
    residual = first_order_optimality_residual(
        lp_solution,
        data,
        calculate_objective_gradient,
        {
            "nonconvex_weight": 0.0,
            "target_utilization": TARGET_UTILIZATION,
        },
    )

    assert np.isfinite(residual)
    assert residual >= 0.0
    assert residual < 1e-4


def test_failed_solver_run_is_preserved():
    record = rq.failed_quartic_record(
        "low",
        1000.0,
        "lp_warm_start",
        True,
        123.0,
        0.25,
        "fingerprint",
        RuntimeError("synthetic solver failure"),
        "solve",
    )

    assert set(QUARTIC_ALL_RUNS_COLUMNS).issubset(record)
    assert record["solver_success"] is False
    assert record["feasible"] is False
    assert record["converged"] is False
    assert record["accepted"] is False
    assert "synthetic solver failure" in record["notes"]
    assert record["runtime_seconds"] == pytest.approx(0.25)


def _synthetic_all_runs():
    rows = []

    for scenario in SCENARIOS:
        for weight in (1.0, 1000.0):
            for index, initialization in enumerate(INITIALIZATIONS):
                accepted = initialization == "lp_warm_start"
                rows.append({
                    "scenario": scenario,
                    "quartic_weight": weight,
                    "initialization": initialization,
                    "initialization_label": initialization,
                    "init_feasible": True,
                    "init_total_objective": 100.0 + index,
                    "solver_success": True,
                    "solver_status": "gtol",
                    "solver_message": "gtol",
                    "iterations": 10 + index,
                    "runtime_seconds": 1.0 + index,
                    "operating_cost": 800.0 + weight / 1000.0,
                    "total_objective": 900.0 + weight / 1000.0,
                    "regularization_penalty": weight / 1000.0,
                    "fulfilment_rate_percent": 100.0,
                    "mean_warehouse_utilization": 0.3,
                    "mean_cross_warehouse_variance": 1e-3,
                    "max_cross_warehouse_variance": 2e-3,
                    "utilization_target_mae": 0.1,
                    "max_target_deviation": 0.2,
                    "feasible": True,
                    "converged": accepted,
                    "accepted": accepted,
                    "max_equality_violation": 1e-12,
                    "max_inequality_violation": 0.0,
                    "max_inventory_balance_error": 1e-12,
                    "max_demand_balance_error": 1e-12,
                    "max_warehouse_capacity_violation": 0.0,
                    "max_supplier_capacity_violation": 0.0,
                    "minimum_variable": 0.0,
                    "max_procurement_beyond_horizon": 0.0,
                    "solver_optimality": 1e-7,
                    "first_order_optimality_residual": 1e-6,
                    "optimality_threshold": 1e-4,
                    "feasibility_tolerance": 1e-6,
                    "total_demand": 1000.0,
                    "total_shortage": 0.0,
                    "data_fingerprint": "fingerprint",
                    "notes": "accepted",
                    "rejection_reasons": "",
                })

    return pd.DataFrame(rows, columns=QUARTIC_ALL_RUNS_COLUMNS)


def test_multiple_weights_and_scenarios_are_summarized():
    all_runs = _synthetic_all_runs()

    assert len(all_runs) == (
        len(SCENARIOS) * 2 * len(INITIALIZATIONS)
    )

    summary = summarize_quartic_runs(all_runs)

    assert list(summary.columns) == QUARTIC_SUMMARY_COLUMNS
    assert len(summary) == len(SCENARIOS) * 2
    assert set(summary["scenario"]) == set(SCENARIOS)
    assert set(summary["quartic_weight"]) == {1.0, 1000.0}

    first = summary[
        (summary["scenario"] == "low")
        & np.isclose(summary["quartic_weight"], 1.0)
    ].iloc[0]

    assert first["run_count"] == 2
    assert first["feasible_count"] == 2
    assert first["converged_count"] == 1
    assert first["accepted_count"] == 1
    assert first["best_initialization"] == "lp_warm_start"


def _write_synthetic_study(output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_runs = _synthetic_all_runs()
    summary = summarize_quartic_runs(all_runs)

    diagnostics = all_runs.copy()
    for column in SOLVER_DIAGNOSTICS_COLUMNS:
        if column not in diagnostics.columns:
            diagnostics[column] = np.nan
    diagnostics = diagnostics[SOLVER_DIAGNOSTICS_COLUMNS]

    comparison = pd.DataFrame([
        {
            "scenario": scenario,
            "model": model,
            "selection": selection,
            "quartic_weight": 0.0,
            "initialization": "",
            "lambda_value": 0.0,
            "operating_cost": 800.0,
            "fulfilment_rate_percent": 100.0,
            "mean_warehouse_utilization": 0.3,
            "mean_cross_warehouse_variance": 1e-3,
            "utilization_target_mae": 0.1,
            "max_target_deviation": 0.2,
            "feasible": True,
            "converged": True,
            "solver_status": "optimal",
            "first_order_optimality_residual": 1e-7,
            "runtime_seconds": 0.1,
        }
        for scenario in SCENARIOS
        for model, selection in (
            ("LP", "LP baseline"),
            ("Variance", "Convex variance (criterion E)"),
            ("Quartic", "Quartic selected"),
        )
    ], columns=THREE_MODEL_COMPARISON_COLUMNS)

    all_runs.to_csv(output_dir / "quartic_all_runs.csv", index=False)
    summary.to_csv(output_dir / "quartic_summary.csv", index=False)
    diagnostics.to_csv(
        output_dir / "solver_diagnostics.csv", index=False
    )
    comparison.to_csv(
        output_dir / "three_model_comparison.csv", index=False
    )
    (output_dir / "experiment_metadata.json").write_text(
        json.dumps({
            "weight_grid": [1.0, 1000.0],
            "optimality_tolerance": 1e-4,
        }),
        encoding="utf-8",
    )

    return all_runs, summary


def test_csv_output_generation_and_dashboard_loading(tmp_path):
    all_runs, summary = _write_synthetic_study(tmp_path)

    loaded = load_quartic_study(tmp_path)

    assert loaded["all_runs"] is not None
    assert loaded["summary"] is not None
    assert loaded["solver_diagnostics"] is not None
    assert loaded["three_model_comparison"] is not None
    assert loaded["metadata"]["weight_grid"] == [1.0, 1000.0]

    assert len(loaded["all_runs"]) == len(all_runs)
    assert len(loaded["summary"]) == len(summary)

    filtered = filter_quartic_runs(
        loaded["all_runs"],
        scenario="low",
        weight=1.0,
        initialization="lp_warm_start",
    )
    assert len(filtered) == 1
    assert filtered.iloc[0]["scenario"] == "low"
    assert filtered.iloc[0]["initialization"] == "lp_warm_start"

    assert available_weights(loaded["all_runs"], "low") == [
        1.0,
        1000.0,
    ]


def test_missing_dashboard_files_return_none(tmp_path):
    loaded = load_quartic_study(tmp_path)

    assert loaded["all_runs"] is None
    assert loaded["summary"] is None
    assert loaded["metadata"] is None


def test_missing_required_columns_are_rejected(tmp_path):
    frame = _synthetic_all_runs().drop(columns=["quartic_weight"])
    frame.to_csv(tmp_path / "quartic_all_runs.csv", index=False)

    with pytest.raises(ValueError, match="missing required columns"):
        load_quartic_study(tmp_path)
