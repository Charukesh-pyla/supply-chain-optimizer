
import numpy as np


def calculate_arrivals(procurement, lead_times):
    """
    Calculate warehouse arrivals from procurement decisions.

    procurement shape:
        (suppliers, warehouses, products, days)

    lead_times shape:
        (suppliers,)
    """

    S, W, P, T = procurement.shape

    arrivals = np.zeros((W, P, T), dtype=float)

    for s in range(S):
        lead = int(lead_times[s])

        for t in range(T):
            arrival_day = t + lead

            if arrival_day < T:
                arrivals[:, :, arrival_day] += procurement[
                    s, :, :, t
                ]

    return arrivals


def calculate_inventory_balance(
    procurement,
    shipments,
    inventory,
    initial_inventory,
    lead_times
):
    """
    Return inventory balance residuals.

    A valid solution has residuals approximately equal to zero.
    """

    arrivals = calculate_arrivals(procurement, lead_times)

    W, P, T = inventory.shape

    residuals = np.zeros((W, P, T), dtype=float)

    for t in range(T):

        previous_inventory = (
            initial_inventory
            if t == 0
            else inventory[:, :, t - 1]
        )

        total_shipments = shipments[:, :, :, t].sum(axis=1)

        residuals[:, :, t] = (
            inventory[:, :, t]
            - previous_inventory
            - arrivals[:, :, t]
            + total_shipments
        )

    return residuals


def calculate_demand_balance(shipments, shortage, demand):
    """
    Demand must equal fulfilled quantity plus unmet quantity.
    """

    fulfilled = shipments.sum(axis=0)

    return fulfilled + shortage - demand


def calculate_warehouse_capacity_residual(
    inventory,
    warehouse_capacities
):
    """
    Positive residual means warehouse capacity is exceeded.
    """

    total_inventory = inventory.sum(axis=1)

    return total_inventory - warehouse_capacities[:, None]


def calculate_supplier_capacity_residual(
    procurement,
    supplier_daily_capacity
):
    """
    Positive residual means supplier daily capacity is exceeded.

    Supplier capacity is shared across all warehouses and products.
    """

    total_orders = procurement.sum(axis=(1, 2))

    return total_orders - supplier_daily_capacity[:, None]


def validate_decision_variables(
    procurement,
    shipments,
    inventory,
    shortage,
    initial_inventory,
    demand,
    lead_times,
    warehouse_capacities,
    supplier_daily_capacity,
    tolerance=1e-6
):
    """
    Validate dimensions, non-negativity, lead times,
    inventory balance, demand balance and capacities.
    """

    S, W, P, T = procurement.shape

    assert shipments.shape == (
        W, demand.shape[1], P, T
    )

    assert inventory.shape == (W, P, T)

    assert shortage.shape == (
        demand.shape[1], P, T
    )

    assert initial_inventory.shape == (W, P)

    assert demand.shape == (
        T, demand.shape[1], P
    )

    arrays = [
        procurement,
        shipments,
        inventory,
        shortage
    ]

    if not all(np.all(np.isfinite(x)) for x in arrays):
        raise ValueError("Non-finite decision variable detected")

    if any(np.min(x) < -tolerance for x in arrays):
        raise ValueError("Negative decision variable detected")

    # Orders arriving beyond the horizon are excluded.
    for s in range(S):
        lead = int(lead_times[s])

        for t in range(T):
            if t + lead >= T:
                if np.any(np.abs(procurement[s, :, :, t]) > tolerance):
                    raise ValueError(
                        "Procurement order arrives beyond planning horizon"
                    )

    inventory_residual = calculate_inventory_balance(
        procurement,
        shipments,
        inventory,
        initial_inventory,
        lead_times
    )

    demand_residual = calculate_demand_balance(
        shipments,
        shortage,
        demand.transpose(1, 2, 0)
    )

    warehouse_residual = calculate_warehouse_capacity_residual(
        inventory,
        warehouse_capacities
    )

    supplier_residual = calculate_supplier_capacity_residual(
        procurement,
        supplier_daily_capacity
    )

    checks = {
        "inventory_balance": (
            np.max(np.abs(inventory_residual)) <= tolerance
        ),
        "demand_balance": (
            np.max(np.abs(demand_residual)) <= tolerance
        ),
        "warehouse_capacity": (
            np.max(warehouse_residual) <= tolerance
        ),
        "supplier_capacity": (
            np.max(supplier_residual) <= tolerance
        ),
        "nonnegative_variables": all(
            np.min(x) >= -tolerance for x in arrays
        )
    }

    return {
        "checks": checks,
        "overall_pass": all(checks.values()),
        "max_inventory_balance_error": float(
            np.max(np.abs(inventory_residual))
        ),
        "max_demand_balance_error": float(
            np.max(np.abs(demand_residual))
        ),
        "max_warehouse_capacity_violation": float(
            max(0.0, np.max(warehouse_residual))
        ),
        "max_supplier_capacity_violation": float(
            max(0.0, np.max(supplier_residual))
        )
    }
