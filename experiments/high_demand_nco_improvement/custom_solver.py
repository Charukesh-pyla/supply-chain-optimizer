"""Isolated trust-constr solver for experimental objective functions.

The constraints, variable packing, fixed procurement variables, bounds,
solver options and feasibility diagnostics mirror the production sparse
solver. Only the objective and gradient callables are pluggable.
"""

import numpy as np

from scipy.optimize import minimize, Bounds, LinearConstraint, BFGS

from supply_chain_optimizer.optimization.solver import (
    create_initial_solution,
)
from supply_chain_optimizer.optimization.sparse_solver import (
    build_sparse_constraints,
)


def solve_supply_chain_custom(
    data,
    objective_function,
    gradient_function,
    max_iterations=1000,
    tolerance=1e-6,
    initial_solution=None,
):
    """Solve with the production constraints and a custom objective."""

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
    total_variables = sum(sizes)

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
        q, x, inventory, shortage = unpack(z)

        return objective_function(
            q, x, inventory, shortage, data
        )["total_cost"]

    def objective_jacobian(z):
        q, x, inventory, shortage = unpack(z)

        gradients = gradient_function(
            q, x, inventory, shortage, data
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

    equality_constraint = LinearConstraint(A_eq, b_eq, b_eq)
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

    q, x, inventory, shortage = unpack(result.x)

    components = objective_function(
        q, x, inventory, shortage, data
    )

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
            np.min(inventory),
            np.min(shortage),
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
        "inventory": inventory,
        "shortage": shortage,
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
        "solver_type": "custom_objective_trust-constr",
    }
