"""Isolated load-balancing objective used only by this validation experiment.

The production objective is not modified. This objective keeps every existing
operating-cost term unchanged and adds:

    weight * mean_t Var_w(utilization[w, t])

where utilization[w, t] = sum_p inventory[w, p, t] / capacity[w].

Unlike the production regularizer, this penalty does not reference the fixed
0.45 target. A zero penalty means warehouses are equally utilized on each day,
not necessarily that they are at 45%.
"""

import numpy as np

from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
    calculate_objective_gradient,
)


def calculate_utilization(inventory, warehouse_capacities):
    """Warehouse utilization with shape (warehouses, days)."""

    inventory = np.asarray(inventory, dtype=float)
    capacities = np.asarray(warehouse_capacities, dtype=float)

    return inventory.sum(axis=1) / capacities[:, None]


def calculate_cross_warehouse_variance(inventory, warehouse_capacities):
    """Mean and maximum daily variance across warehouses."""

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
    """Existing operating costs plus the variance penalty."""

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
    """Analytical gradient of operating cost plus variance penalty."""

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
