
import numpy as np

from scipy.optimize import minimize, Bounds, LinearConstraint, BFGS
from scipy.sparse import coo_matrix

from supply_chain_optimizer.optimization.solver import (
    create_initial_solution,
)
from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
    calculate_objective_gradient,
)


def build_sparse_constraints(data, shapes, sizes, free_indices):
    """Build sparse linear equality and inequality constraints."""

    S = len(data["suppliers"])
    W = len(data["warehouses"])
    P = len(data["products"])
    R = len(data["stores"])
    T = len(data["dates"])

    q_size, x_size, inv_size, u_size = sizes
    total_variables = sum(sizes)

    inventory_offset = q_size + x_size
    shortage_offset = inventory_offset + inv_size

    reduced_map = np.full(total_variables, -1, dtype=int)
    reduced_map[free_indices] = np.arange(len(free_indices))

    eq_rows, eq_cols, eq_values = [], [], []
    eq_rhs = np.zeros(inv_size + u_size, dtype=float)

    ineq_rows, ineq_cols, ineq_values = [], [], []
    ineq_rhs = np.zeros(W * T + S * T, dtype=float)

    def add_entry(rows, cols, values, row, full_col, value):
        reduced_col = reduced_map[full_col]
        if reduced_col >= 0:
            rows.append(row)
            cols.append(reduced_col)
            values.append(value)

    # Inventory balance.
    for w in range(W):
        for p in range(P):
            for t in range(T):

                row = (w * P + p) * T + t
                current_inv = inventory_offset + row

                add_entry(
                    eq_rows, eq_cols, eq_values,
                    row, current_inv, 1.0,
                )

                if t == 0:
                    eq_rhs[row] = data["initial_inventory"][w, p]
                else:
                    previous_inv = (
                        inventory_offset
                        + (w * P + p) * T
                        + t - 1
                    )
                    add_entry(
                        eq_rows, eq_cols, eq_values,
                        row, previous_inv, -1.0,
                    )

                for r in range(R):
                    shipment_index = (
                        ((w * R + r) * P + p) * T + t
                    )
                    add_entry(
                        eq_rows, eq_cols, eq_values,
                        row, q_size + shipment_index, 1.0,
                    )

                for s in range(S):
                    order_day = t - int(data["lead_times"][s])

                    if order_day >= 0:
                        procurement_index = (
                            ((s * W + w) * P + p) * T
                            + order_day
                        )
                        add_entry(
                            eq_rows, eq_cols, eq_values,
                            row, procurement_index, -1.0,
                        )

    # Demand balance.
    demand_offset = inv_size

    for r in range(R):
        for p in range(P):
            for t in range(T):

                row = demand_offset + (r * P + p) * T + t
                eq_rhs[row] = data["demand"][t, r, p]

                for w in range(W):
                    shipment_index = (
                        ((w * R + r) * P + p) * T + t
                    )
                    add_entry(
                        eq_rows, eq_cols, eq_values,
                        row, q_size + shipment_index, 1.0,
                    )

                shortage_index = (
                    shortage_offset + (r * P + p) * T + t
                )
                add_entry(
                    eq_rows, eq_cols, eq_values,
                    row, shortage_index, 1.0,
                )

    # Warehouse capacity.
    for w in range(W):
        for t in range(T):

            row = w * T + t
            ineq_rhs[row] = data["warehouse_capacities"][w]

            for p in range(P):
                inventory_index = (
                    inventory_offset
                    + (w * P + p) * T + t
                )
                add_entry(
                    ineq_rows, ineq_cols, ineq_values,
                    row, inventory_index, 1.0,
                )

    # Supplier daily capacity.
    supplier_offset = W * T

    for s in range(S):
        for t in range(T):

            row = supplier_offset + s * T + t
            ineq_rhs[row] = data["supplier_daily_capacity"][s]

            for w in range(W):
                for p in range(P):
                    procurement_index = (
                        ((s * W + w) * P + p) * T + t
                    )
                    add_entry(
                        ineq_rows, ineq_cols, ineq_values,
                        row, procurement_index, 1.0,
                    )

    n_free = len(free_indices)

    A_eq = coo_matrix(
        (eq_values, (eq_rows, eq_cols)),
        shape=(inv_size + u_size, n_free),
    ).tocsr()

    A_ineq = coo_matrix(
        (ineq_values, (ineq_rows, ineq_cols)),
        shape=(W * T + S * T, n_free),
    ).tocsr()

    return A_eq, eq_rhs, A_ineq, ineq_rhs


def solve_supply_chain_sparse(
    data,
    nonconvex_weight=1.0,
    target_utilization=0.45,
    max_iterations=500,
    tolerance=1e-6,
    initial_solution=None,
):
    """
    Solve the non-convex supply-chain model using trust-constr.

    An LP solution can be supplied as a feasible warm start.
    The returned solution includes explicit feasibility diagnostics.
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
    q_size, x_size, inv_size, u_size = sizes
    total_variables = sum(sizes)

    # Use LP solution as warm start when provided.
    if initial_solution is not None:
        q0 = np.asarray(
            initial_solution["procurement"], dtype=float
        ).copy()
        x0 = np.asarray(
            initial_solution["shipments"], dtype=float
        ).copy()
        inv0 = np.asarray(
            initial_solution["inventory"], dtype=float
        ).copy()
        u0 = np.asarray(
            initial_solution["shortage"], dtype=float
        ).copy()
    else:
        q0, x0, inv0, u0 = create_initial_solution(data)

    full_initial = np.concatenate([
        q0.ravel(),
        x0.ravel(),
        inv0.ravel(),
        u0.ravel(),
    ])

    # Fix procurement that cannot arrive within the horizon.
    fixed_mask = np.zeros(total_variables, dtype=bool)

    for s in range(S):
        lead = int(data["lead_times"][s])

        for w in range(W):
            for p in range(P):
                for t in range(T):
                    if t + lead >= T:
                        index = (
                            ((s * W + w) * P + p) * T + t
                        )
                        fixed_mask[index] = True

    free_indices = np.flatnonzero(~fixed_mask)
    z0 = full_initial[free_indices].copy()

    def reconstruct(z):
        full = full_initial.copy()
        full[free_indices] = z
        return full

    def unpack(z):
        full = reconstruct(z)
        arrays = []
        start = 0

        for shape, size in zip(shapes, sizes):
            arrays.append(
                full[start:start + size].reshape(shape)
            )
            start += size

        return arrays

    def objective(z):
        q, x, inv, u = unpack(z)

        return calculate_objective(
            q, x, inv, u, data,
            nonconvex_weight=nonconvex_weight,
            target_utilization=target_utilization,
        )["total_cost"]

    def objective_jacobian(z):
        q, x, inv, u = unpack(z)

        gradients = calculate_objective_gradient(
            q, x, inv, u, data,
            nonconvex_weight=nonconvex_weight,
            target_utilization=target_utilization,
        )

        full_gradient = np.concatenate([
            gradients[0].ravel(),
            gradients[1].ravel(),
            gradients[2].ravel(),
            gradients[3].ravel(),
        ])

        return full_gradient[free_indices]

    A_eq, b_eq, A_ineq, b_ineq = build_sparse_constraints(
        data, shapes, sizes, free_indices
    )

    equality_constraint = LinearConstraint(
        A_eq, b_eq, b_eq
    )

    inequality_constraint = LinearConstraint(
        A_ineq, -np.inf, b_ineq
    )

    bounds = Bounds(
        np.zeros(len(z0)),
        np.full(len(z0), np.inf),
    )

    result = minimize(
        objective,
        z0,
        method="trust-constr",
        jac=objective_jacobian,
        hess=BFGS(),
        bounds=bounds,
        constraints=[
            equality_constraint,
            inequality_constraint,
        ],
        options={
            "maxiter": max_iterations,
            "gtol": tolerance,
            "xtol": tolerance,
            "barrier_tol": tolerance,
            "sparse_jacobian": True,
            "factorization_method": "AugmentedSystem",
            "verbose": 1,
        },
    )

    q, x, inv, u = unpack(result.x)

    # Recalculate objective components.
    components = calculate_objective(
        q, x, inv, u, data,
        nonconvex_weight=nonconvex_weight,
        target_utilization=target_utilization,
    )

    # Explicit feasibility diagnostics.
    z_final = result.x

    equality_residual = A_eq @ z_final - b_eq
    inequality_residual = A_ineq @ z_final - b_ineq

    max_equality_violation = (
        float(np.max(np.abs(equality_residual)))
        if equality_residual.size else 0.0
    )

    max_inequality_violation = (
        float(max(0.0, np.max(inequality_residual)))
        if inequality_residual.size else 0.0
    )

    minimum_variable = float(
        min(
            np.min(q),
            np.min(x),
            np.min(inv),
            np.min(u),
        )
    )

    feasibility_tolerance = 1e-5

    feasible = (
        max_equality_violation <= feasibility_tolerance
        and max_inequality_violation <= feasibility_tolerance
        and minimum_variable >= -feasibility_tolerance
    )

    return {
        "result": result,
        "procurement": q,
        "shipments": x,
        "inventory": inv,
        "shortage": u,
        "objective_components": components,
        "free_variable_count": len(free_indices),
        "fixed_variable_count": total_variables - len(free_indices),
        "equality_matrix_shape": A_eq.shape,
        "inequality_matrix_shape": A_ineq.shape,
        "equality_matrix_nnz": A_eq.nnz,
        "inequality_matrix_nnz": A_ineq.nnz,
        "max_equality_violation": max_equality_violation,
        "max_inequality_violation": max_inequality_violation,
        "minimum_variable": minimum_variable,
        "feasible": feasible,
    }
