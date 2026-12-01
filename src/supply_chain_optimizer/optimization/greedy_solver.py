
import numpy as np

from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
)


def solve_supply_chain_greedy(data):
    """
    Greedy supply-chain baseline.

    Policy:
    - Serve demand from the cheapest warehouse first.
    - Use available inventory before recording shortages.
    - Replenish for future demand using the cheapest supplier.
    - Respect supplier daily procurement capacity.
    - Check warehouse storage capacity before ordering.

    This is a heuristic, not an optimal solution.
    """

    suppliers = data["suppliers"]
    warehouses = data["warehouses"]
    stores = data["stores"]
    products = data["products"]
    dates = data["dates"]

    S = len(suppliers)
    W = len(warehouses)
    R = len(stores)
    P = len(products)
    T = len(dates)

    demand = np.asarray(data["demand"], dtype=float)

    lead_times = np.asarray(
        data["lead_times"], dtype=int
    )

    supplier_capacity = np.asarray(
        data["supplier_daily_capacity"], dtype=float
    )

    warehouse_capacity = np.asarray(
        data["warehouse_capacities"], dtype=float
    )

    procurement_cost = np.asarray(
        data["procurement_cost"], dtype=float
    )

    inbound_cost = np.asarray(
        data["inbound_cost"], dtype=float
    )

    outbound_cost = np.asarray(
        data["outbound_cost"], dtype=float
    )

    # Decision variables: same dimensions as the LP solver.
    q = np.zeros((S, W, P, T))
    x = np.zeros((W, R, P, T))
    inv = np.zeros((W, P, T))
    shortage = np.zeros((R, P, T))

    inventory = np.asarray(
        data["initial_inventory"], dtype=float
    ).copy()

    # Allocate each store-product demand to its cheapest
    # warehouse first.
    def preferred_warehouse_allocation(day):
        allocation = np.zeros((W, R, P))

        for r in range(R):
            for p in range(P):
                remaining = demand[day, r, p]

                warehouse_order = np.argsort(
                    outbound_cost[:, r]
                )

                for w in warehouse_order:
                    if remaining <= 1e-9:
                        break

                    allocation[w, r, p] += remaining
                    remaining = 0.0

        return allocation

    # Process each day.
    for t in range(T):

        # 1. Receive orders whose lead times have elapsed.
        for s in range(S):
            arrival_day = t - lead_times[s]

            if arrival_day >= 0:
                inventory += q[
                    s, :, :, arrival_day
                ]

        # 2. Fulfil today's demand.
        for r in range(R):
            for p in range(P):

                remaining = demand[t, r, p]

                warehouse_order = np.argsort(
                    outbound_cost[:, r]
                )

                for w in warehouse_order:
                    if remaining <= 1e-9:
                        break

                    shipped = min(
                        inventory[w, p],
                        remaining
                    )

                    if shipped > 0:
                        x[w, r, p, t] += shipped
                        inventory[w, p] -= shipped
                        remaining -= shipped

                shortage[r, p, t] = max(
                    0.0, remaining
                )

        # 3. Record end-of-day inventory.
        inv[:, :, t] = inventory

        # 4. Replenish inventory for future demand.
        for s in range(S):

            arrival_day = t + lead_times[s]

            # Ignore orders arriving outside the horizon.
            if arrival_day >= T:
                continue

            target_allocation = (
                preferred_warehouse_allocation(arrival_day)
            )

            # Estimate inventory at the arrival day,
            # including previously scheduled receipts.
            projected_inventory = inventory.copy()

            for other_s in range(S):

                previous_order_day = (
                    arrival_day - lead_times[other_s]
                )

                if 0 <= previous_order_day <= t:
                    projected_inventory += q[
                        other_s,
                        :,
                        :,
                        previous_order_day,
                    ]

            # Supplier capacity is shared across all
            # warehouses and products for this order day.
            remaining_supplier_capacity = (
                supplier_capacity[s]
            )

            # Sort warehouse-product combinations by
            # procurement + inbound transportation cost.
            candidates = []

            for w in range(W):
                for p in range(P):

                    unit_cost = (
                        procurement_cost[s, p]
                        + inbound_cost[s, w]
                    )

                    candidates.append(
                        (unit_cost, w, p)
                    )

            candidates.sort(key=lambda item: item[0])

            for _, w, p in candidates:

                if remaining_supplier_capacity <= 1e-9:
                    break

                target = target_allocation[w, :, p].sum()

                required = max(
                    0.0,
                    target - projected_inventory[w, p],
                )

                if required <= 1e-9:
                    continue

                # Respect warehouse storage capacity.
                warehouse_free_space = max(
                    0.0,
                    warehouse_capacity[w]
                    - projected_inventory[w, :].sum(),
                )

                order_quantity = min(
                    required,
                    remaining_supplier_capacity,
                    warehouse_free_space,
                )

                if order_quantity <= 1e-9:
                    continue

                q[s, w, p, t] += order_quantity

                projected_inventory[w, p] += (
                    order_quantity
                )

                remaining_supplier_capacity -= (
                    order_quantity
                )

    # 5. Calculate operating-cost components.
    components = calculate_objective(
        q,
        x,
        inv,
        shortage,
        data,
        nonconvex_weight=0.0,
        target_utilization=0.45,
    )

    return {
        "procurement": q,
        "shipments": x,
        "inventory": inv,
        "shortage": shortage,
        "objective_components": components,
        "method": "greedy",
    }
