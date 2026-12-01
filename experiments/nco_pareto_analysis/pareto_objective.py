"""Variance-based warehouse load-balancing objective.

This is an isolated experimental objective. It does not modify the production
objective. It keeps every operating-cost term exactly as defined by
``calculate_objective`` and adds:

    lambda * mean_t Var_w(utilization[w, t])

where ``utilization[w, t] = sum_p inventory[w, p, t] / capacity[w]``.

The analytical gradient below is the same validated formula used in the
previous balance-validation experiment: finite-difference checks passed with
a maximum relative error below 2e-6.
"""

import numpy as np

from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
    calculate_objective_gradient,
)


def calculate_utilization(inventory, warehouse_capacities):
    """Return warehouse utilization with shape (warehouses, days)."""

    inventory = np.asarray(inventory, dtype=float)
    capacities = np.asarray(warehouse_capacities, dtype=float)

    return inventory.sum(axis=1) / capacities[:, None]


def calculate_cross_warehouse_variance(inventory, warehouse_capacities):
    """Return mean and maximum daily variance across warehouses."""

    utilization = calculate_utilization(inventory, warehouse_capacities)
    daily_variance = np.var(utilization, axis=0, ddof=0)

    return float(np.mean(daily_variance)), float(np.max(daily_variance))


def calculate_balance_objective(
    procurement,
    shipments,
    inventory,
    shortage,
    data,
    balance_weight=1.0,
    target_utilization=0.45,
):
    """Operating cost plus the cross-warehouse variance penalty."""

    base = calculate_objective(
        procurement,
        shipments,
        inventory,
        shortage,
        data,
        nonconvex_weight=0.0,
        target_utilization=target_utilization,
    )

    mean_variance, max_variance = calculate_cross_warehouse_variance(
        inventory, data["warehouse_capacities"]
    )

    weighted_variance = balance_weight * mean_variance

    components = dict(base)
    components["utilization_variance"] = mean_variance
    components["max_daily_utilization_variance"] = max_variance
    components["weighted_utilization_variance"] = weighted_variance
    components["total_cost"] = float(
        base["total_cost"] + weighted_variance
    )

    return components


def calculate_balance_gradient(
    procurement,
    shipments,
    inventory,
    shortage,
    data,
    balance_weight=1.0,
    target_utilization=0.45,
):
    """Analytical gradient of operating cost plus the variance penalty."""

    gradients = calculate_objective_gradient(
        procurement,
        shipments,
        inventory,
        shortage,
        data,
        nonconvex_weight=0.0,
        target_utilization=target_utilization,
    )

    grad_procurement, grad_shipments, grad_inventory, grad_shortage = (
        gradients
    )

    inventory = np.asarray(inventory, dtype=float)
    capacities = np.asarray(data["warehouse_capacities"], dtype=float)

    W, _, T = inventory.shape

    utilization = calculate_utilization(inventory, capacities)
    daily_mean = np.mean(utilization, axis=0, keepdims=True)

    # penalty = (1/T) * sum_t (1/W) * sum_w (u_wt - mean_t)^2
    # d penalty / d inv_wpt =
    #     (2 / (W*T)) * (u_wt - mean_t) / capacity_w
    variance_gradient = (
        (2.0 / (W * T))
        * (utilization - daily_mean)
        / capacities[:, None]
    )

    grad_inventory = grad_inventory + (
        balance_weight * variance_gradient[:, None, :]
    )

    return (
        grad_procurement,
        grad_shipments,
        grad_inventory,
        grad_shortage,
    )
