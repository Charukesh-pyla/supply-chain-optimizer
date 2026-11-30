
import numpy as np


def calculate_objective(
    procurement,
    shipments,
    inventory,
    shortage,
    data,
    nonconvex_weight=1.0,
    target_utilization=0.45
):
    """
    Calculate the total supply-chain optimization objective.

    Tensor shapes:
        procurement: (S, W, P, T)
        shipments:   (W, R, P, T)
        inventory:   (W, P, T)
        shortage:    (R, P, T)

    The objective includes:
        1. Procurement cost
        2. Inbound transportation cost
        3. Outbound transportation cost
        4. Inventory holding cost
        5. Shortage penalty
        6. Non-convex warehouse utilization regularizer
    """

    procurement = np.asarray(procurement, dtype=float)
    shipments = np.asarray(shipments, dtype=float)
    inventory = np.asarray(inventory, dtype=float)
    shortage = np.asarray(shortage, dtype=float)

    procurement_cost = np.asarray(data["procurement_cost"])
    inbound_cost = np.asarray(data["inbound_cost"])
    outbound_cost = np.asarray(data["outbound_cost"])
    warehouse_capacities = np.asarray(
        data["warehouse_capacities"]
    )

    holding_rate = float(data["holding_cost"])
    shortage_penalty = float(data["shortage_penalty"])

    # 1. Procurement cost
    procurement_total = np.sum(
        procurement * procurement_cost[:, None, :, None]
    )

    # 2. Inbound transportation cost
    inbound_total = np.sum(
        procurement * inbound_cost[:, :, None, None]
    )

    # 3. Outbound transportation cost
    outbound_total = np.sum(
        shipments * outbound_cost[:, :, None, None]
    )

    # 4. Inventory holding cost
    holding_total = holding_rate * np.sum(inventory)

    # 5. Shortage penalty
    shortage_total = shortage_penalty * np.sum(shortage)

    # 6. Non-convex utilization regularizer
    warehouse_inventory = inventory.sum(axis=1)

    utilization = (
        warehouse_inventory /
        warehouse_capacities[:, None]
    )

    nonconvex_regularizer = np.sum(
        (utilization**2 - target_utilization**2)**2
    )

    weighted_regularizer = (
        nonconvex_weight * nonconvex_regularizer
    )

    total = (
        procurement_total
        + inbound_total
        + outbound_total
        + holding_total
        + shortage_total
        + weighted_regularizer
    )

    return {
        "procurement_cost": float(procurement_total),
        "inbound_transport_cost": float(inbound_total),
        "outbound_transport_cost": float(outbound_total),
        "holding_cost": float(holding_total),
        "shortage_cost": float(shortage_total),
        "nonconvex_regularizer": float(nonconvex_regularizer),
        "weighted_nonconvex_cost": float(weighted_regularizer),
        "total_cost": float(total)
    }

def calculate_objective_gradient(
    procurement,
    shipments,
    inventory,
    shortage,
    data,
    nonconvex_weight=1.0,
    target_utilization=0.45
):
    """Analytical gradient of the supply-chain objective."""

    procurement = np.asarray(procurement, dtype=float)
    shipments = np.asarray(shipments, dtype=float)
    inventory = np.asarray(inventory, dtype=float)
    shortage = np.asarray(shortage, dtype=float)

    procurement_cost = np.asarray(data["procurement_cost"])
    inbound_cost = np.asarray(data["inbound_cost"])
    outbound_cost = np.asarray(data["outbound_cost"])
    warehouse_capacities = np.asarray(data["warehouse_capacities"])

    grad_procurement = (
        procurement_cost[:, None, :, None]
        + inbound_cost[:, :, None, None]
    )
    grad_procurement = np.broadcast_to(
        grad_procurement, procurement.shape
    ).copy()

    grad_shipments = np.broadcast_to(
        outbound_cost[:, :, None, None],
        shipments.shape
    ).copy()

    holding_rate = float(data["holding_cost"])
    grad_inventory = np.full_like(inventory, holding_rate)

    utilization = (
        inventory.sum(axis=1)
        / warehouse_capacities[:, None]
    )

    regularizer_gradient = (
        4.0
        * nonconvex_weight
        * utilization
        * (utilization**2 - target_utilization**2)
        / warehouse_capacities[:, None]
    )

    grad_inventory += regularizer_gradient[:, None, :]

    grad_shortage = np.full_like(
        shortage, float(data["shortage_penalty"])
    )

    return (
        grad_procurement,
        grad_shipments,
        grad_inventory,
        grad_shortage
    )

