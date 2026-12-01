"""Unit and integration tests for the supply-chain optimizer.

Run with:

    python -m pytest tests -q

The tests use the repository's bundled (small, trusted) data. They are
read-only and do not run the full non-convex optimisation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from supply_chain_optimizer.optimization.constraints import (  # noqa: E402
    calculate_arrivals,
    calculate_demand_balance,
    calculate_inventory_balance,
    calculate_supplier_capacity_residual,
    calculate_warehouse_capacity_residual,
    validate_decision_variables,
)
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


@pytest.fixture(scope="module")
def data():
    return prepare_optimization_data(
        PROJECT_ROOT, horizon_days=8, demand_scenario="expected"
    )


@pytest.fixture(scope="module")
def lp_solution(data):
    return solve_supply_chain_lp(data)


def test_data_dimensions_and_finiteness(data):
    S, W, R, P, T = 3, 3, 4, 8, 8
    assert data["demand"].shape == (T, R, P)
    assert data["initial_inventory"].shape == (W, P)
    assert data["procurement_cost"].shape == (S, P)
    assert data["inbound_cost"].shape == (S, W)
    assert data["outbound_cost"].shape == (W, R)
    assert np.isfinite(data["demand"]).all()
    assert (data["demand"] >= 0).all()
    assert (data["warehouse_capacities"] > 0).all()
    assert (data["supplier_daily_capacity"] > 0).all()


def test_demand_scenario_ordering(data):
    low = prepare_optimization_data(
        PROJECT_ROOT, horizon_days=8, demand_scenario="low"
    )
    high = prepare_optimization_data(
        PROJECT_ROOT, horizon_days=8, demand_scenario="high"
    )
    assert low["demand"].sum() < data["demand"].sum() < high["demand"].sum()


def test_invalid_scenario_rejected():
    with pytest.raises(ValueError):
        prepare_optimization_data(
            PROJECT_ROOT, horizon_days=8, demand_scenario="not-a-scenario"
        )


def test_invalid_horizon_rejected():
    with pytest.raises(ValueError):
        prepare_optimization_data(
            PROJECT_ROOT, horizon_days=0, demand_scenario="expected"
        )


def test_lp_solution_is_feasible(data, lp_solution):
    procurement = lp_solution["procurement"]
    shipments = lp_solution["shipments"]
    inventory = lp_solution["inventory"]
    shortage = lp_solution["shortage"]

    assert validate_decision_variables(
        procurement,
        shipments,
        inventory,
        shortage,
        data["initial_inventory"],
        data["demand"],
        data["lead_times"],
        data["warehouse_capacities"],
        data["supplier_daily_capacity"],
    )

    assert np.max(np.abs(
        calculate_inventory_balance(
            procurement,
            shipments,
            inventory,
            data["initial_inventory"],
            data["lead_times"],
        )
    )) < 1e-6

    assert np.max(np.abs(
        calculate_demand_balance(
            shipments, shortage, data["demand"].transpose(1, 2, 0)
        )
    )) < 1e-6

    assert np.max(
        calculate_warehouse_capacity_residual(
            inventory, data["warehouse_capacities"]
        )
    ) < 1e-6

    assert np.max(
        calculate_supplier_capacity_residual(
            procurement, data["supplier_daily_capacity"]
        )
    ) < 1e-6


def test_lp_objective_matches_manual_cost(data, lp_solution):
    components = lp_solution["objective_components"]
    manual = (
        components["procurement_cost"]
        + components["inbound_transport_cost"]
        + components["outbound_transport_cost"]
        + components["holding_cost"]
        + components["shortage_cost"]
    )
    expected = (
        np.sum(lp_solution["procurement"] * data["procurement_cost"][:, None, :, None])
        + np.sum(lp_solution["procurement"] * data["inbound_cost"][:, :, None, None])
        + np.sum(lp_solution["shipments"] * data["outbound_cost"][:, :, None, None])
        + data["holding_cost"] * np.sum(lp_solution["inventory"])
        + data["shortage_penalty"] * np.sum(lp_solution["shortage"])
    )
    assert np.isclose(manual, expected, rtol=1e-9, atol=1e-9)


def test_gradient_matches_finite_difference(data, lp_solution):
    procurement = lp_solution["procurement"].copy()
    shipments = lp_solution["shipments"].copy()
    inventory = lp_solution["inventory"].copy()
    shortage = lp_solution["shortage"].copy()

    weight = 25_000.0
    grads = calculate_objective_gradient(
        procurement, shipments, inventory, shortage, data,
        nonconvex_weight=weight,
    )

    eps = 1e-6

    def objective(q, x, inv, u):
        return calculate_objective(
            q, x, inv, u, data, nonconvex_weight=weight
        )["total_cost"]

    for name, array, grad in (
        ("procurement", procurement, grads[0]),
        ("shipments", shipments, grads[1]),
        ("inventory", inventory, grads[2]),
        ("shortage", shortage, grads[3]),
    ):
        flat = array.reshape(-1)
        idx = int(np.argmax(np.abs(flat)))
        plus = array.copy()
        minus = array.copy()
        plus.reshape(-1)[idx] += eps
        minus.reshape(-1)[idx] -= eps

        if name == "procurement":
            numeric = (objective(plus, shipments, inventory, shortage)
                       - objective(minus, shipments, inventory, shortage)) / (2 * eps)
        elif name == "shipments":
            numeric = (objective(procurement, plus, inventory, shortage)
                       - objective(procurement, minus, inventory, shortage)) / (2 * eps)
        elif name == "inventory":
            numeric = (objective(procurement, shipments, plus, shortage)
                       - objective(procurement, shipments, minus, shortage)) / (2 * eps)
        else:
            numeric = (objective(procurement, shipments, inventory, plus)
                       - objective(procurement, shipments, inventory, minus)) / (2 * eps)

        analytic = grad.reshape(-1)[idx]
        assert np.isclose(numeric, analytic, rtol=1e-4, atol=1e-3), name


def test_arrivals_respect_lead_times(data):
    procurement = np.ones((3, 3, 8, 8))
    arrivals = calculate_arrivals(procurement, data["lead_times"])
    assert arrivals.shape == (3, 8, 8)
    assert np.isfinite(arrivals).all()
    assert (arrivals >= 0).all()
    # Lead times are positive, so day 0 can only receive stock when lead = 0.
    if np.all(np.asarray(data["lead_times"]) > 0):
        assert np.allclose(arrivals[:, :, 0], 0.0)


def test_regularizer_is_nonnegative_and_zero_at_target(data, lp_solution):
    target = 0.45
    inventory = np.zeros_like(lp_solution["inventory"])
    products = inventory.shape[1]
    for w in range(inventory.shape[0]):
        inventory[w, :, :] = target * data["warehouse_capacities"][w] / products

    components = calculate_objective(
        np.zeros_like(lp_solution["procurement"]),
        np.zeros_like(lp_solution["shipments"]),
        inventory,
        np.zeros_like(lp_solution["shortage"]),
        data,
        nonconvex_weight=1.0,
    )
    assert components["nonconvex_regularizer"] == pytest.approx(0.0, abs=1e-12)
    assert components["weighted_nonconvex_cost"] >= 0


def test_negative_decision_variables_flagged(data, lp_solution):
    shortage = lp_solution["shortage"].copy()
    shortage.reshape(-1)[0] = -0.5
    with pytest.raises(ValueError):
        validate_decision_variables(
            lp_solution["procurement"],
            lp_solution["shipments"],
            lp_solution["inventory"],
            shortage,
            data["initial_inventory"],
            data["demand"],
            data["lead_times"],
            data["warehouse_capacities"],
            data["supplier_daily_capacity"],
        )
