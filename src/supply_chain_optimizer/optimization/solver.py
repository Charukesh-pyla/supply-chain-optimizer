
import numpy as np
from scipy.optimize import minimize

from supply_chain_optimizer.optimization.constraints import (
    calculate_inventory_balance,
    calculate_demand_balance,
    calculate_warehouse_capacity_residual,
    calculate_supplier_capacity_residual,
)

from supply_chain_optimizer.optimization.objective import calculate_objective


def create_initial_solution(data):
    """
    Construct a feasible starting solution using available inventory.
    """

    S = len(data["suppliers"])
    W = len(data["warehouses"])
    P = len(data["products"])
    R = len(data["stores"])
    T = len(data["dates"])

    q = np.zeros((S, W, P, T))
    x = np.zeros((W, R, P, T))
    inventory = np.zeros((W, P, T))
    shortage = np.zeros((R, P, T))

    stock = data["initial_inventory"].copy()

    for t in range(T):
        for r in range(R):
            for p in range(P):

                remaining = data["demand"][t, r, p]
                routes = np.argsort(data["outbound_cost"][:, r])

                for w in routes:
                    shipped = min(stock[w, p], remaining)

                    x[w, r, p, t] += shipped
                    stock[w, p] -= shipped
                    remaining -= shipped

                    if remaining <= 1e-9:
                        break

                shortage[r, p, t] = max(0.0, remaining)

        inventory[:, :, t] = stock

    return q, x, inventory, shortage


def solve_supply_chain(
    data,
    nonconvex_weight=1.0,
    target_utilization=0.45,
    max_iterations=500,
    tolerance=1e-6,
):
    """
    Solve the non-convex supply-chain optimization model using SLSQP.

    Variables fixed to zero are excluded from the optimization vector
    to avoid numerical differentiation problems with equal bounds.
    """

    S = len(data["suppliers"])
    W = len(data["warehouses"])
    P = len(data["products"])
    R = len(data["stores"])
    T = len(data["dates"])

    shapes = [
        (S, W, P, T),
        (W, R, P, T),
        (W, P, T),
        (R, P, T),
    ]

    sizes = [int(np.prod(shape)) for shape in shapes]

    def pack(q, x, inv, u):
        return np.concatenate([
            q.ravel(),
            x.ravel(),
            inv.ravel(),
            u.ravel(),
        ])

    def unpack(v):
        arrays = []
        start = 0

        for shape, size in zip(shapes, sizes):
            arrays.append(
                v[start:start + size].reshape(shape)
            )
            start += size

        return arrays

    # Construct feasible initial solution.
    q0, x0, inv0, u0 = create_initial_solution(data)
    full_initial = pack(q0, x0, inv0, u0)

    # Identify procurement variables that cannot arrive within the horizon.
    fixed_mask = np.zeros(len(full_initial), dtype=bool)

    for s in range(S):
        lead = int(data["lead_times"][s])

        for t in range(T):
            if t + lead >= T:
                for w in range(W):
                    for p in range(P):
                        index = (
                            s * W * P * T
                            + w * P * T
                            + p * T
                            + t
                        )
                        fixed_mask[index] = True

    free_indices = np.where(~fixed_mask)[0]

    # Reduced decision vector contains only free variables.
    z0 = full_initial[free_indices].copy()

    def reconstruct(z):
        full = full_initial.copy()
        full[free_indices] = z
        return full

    def objective(z):
        q, x, inv, u = unpack(reconstruct(z))

        return calculate_objective(
            q, x, inv, u, data,
            nonconvex_weight=nonconvex_weight,
            target_utilization=target_utilization,
        )["total_cost"]

    def equality_constraints(z):
        q, x, inv, u = unpack(reconstruct(z))

        inventory_residual = calculate_inventory_balance(
            q,
            x,
            inv,
            data["initial_inventory"],
            data["lead_times"],
        )

        demand_residual = calculate_demand_balance(
            x,
            u,
            data["demand"],
        )

        return np.concatenate([
            inventory_residual.ravel(),
            demand_residual.ravel(),
        ])

    def inequality_constraints(z):
        q, x, inv, u = unpack(reconstruct(z))

        warehouse_residual = calculate_warehouse_capacity_residual(
            inv,
            data["warehouse_capacities"],
        )

        supplier_residual = calculate_supplier_capacity_residual(
            q,
            data["supplier_daily_capacity"],
        )

        return -np.concatenate([
            warehouse_residual.ravel(),
            supplier_residual.ravel(),
        ])

    result = minimize(
        objective,
        z0,
        method="SLSQP",
        bounds=[(0.0, None)] * len(z0),
        constraints=[
            {"type": "eq", "fun": equality_constraints},
            {"type": "ineq", "fun": inequality_constraints},
        ],
        options={
            "maxiter": max_iterations,
            "ftol": tolerance,
            "disp": True,
        },
    )

    # Reconstruct the complete solution.
    full_solution = reconstruct(result.x)
    q, x, inv, u = unpack(full_solution)

    components = calculate_objective(
        q, x, inv, u, data,
        nonconvex_weight=nonconvex_weight,
        target_utilization=target_utilization,
    )

    return {
        "result": result,
        "procurement": q,
        "shipments": x,
        "inventory": inv,
        "shortage": u,
        "objective_components": components,
        "free_variable_count": len(free_indices),
        "fixed_variable_count": len(full_initial) - len(free_indices),
    }
