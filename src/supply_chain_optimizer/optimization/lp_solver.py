
import numpy as np
from scipy.optimize import linprog

from supply_chain_optimizer.optimization.solver import (
    create_initial_solution,
)
from supply_chain_optimizer.optimization.sparse_solver import (
    build_sparse_constraints,
)
from supply_chain_optimizer.optimization.objective import (
    calculate_objective,
)


def solve_supply_chain_lp(data):
    """
    Solve the supply-chain optimization problem as a Linear Program.

    The non-convex regularizer is disabled.
    Uses SciPy HiGHS with sparse constraint matrices.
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

    # --------------------------------------------------
    # Initial solution and fixed procurement variables
    # --------------------------------------------------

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

    # --------------------------------------------------
    # Build sparse constraints
    # --------------------------------------------------

    A_eq, b_eq, A_ineq, b_ineq = build_sparse_constraints(
        data,
        shapes,
        sizes,
        free_indices,
    )

    # --------------------------------------------------
    # Construct the linear objective coefficients
    # --------------------------------------------------

    procurement_coeff = (
        np.broadcast_to(
            data["procurement_cost"][:, None, :, None],
            shapes[0],
        )
        +
        np.broadcast_to(
            data["inbound_cost"][:, :, None, None],
            shapes[0],
        )
    )

    shipment_coeff = np.broadcast_to(
        data["outbound_cost"][:, :, None, None],
        shapes[1],
    )

    inventory_coeff = np.full(
        shapes[2],
        float(data["holding_cost"]),
    )

    shortage_coeff = np.full(
        shapes[3],
        float(data["shortage_penalty"]),
    )

    full_objective = np.concatenate([
        procurement_coeff.ravel(),
        shipment_coeff.ravel(),
        inventory_coeff.ravel(),
        shortage_coeff.ravel(),
    ])

    # Remove coefficients belonging to fixed variables.
    c = full_objective[free_indices]

    # --------------------------------------------------
    # Solve using HiGHS
    # --------------------------------------------------

    result = linprog(
        c=c,
        A_ub=A_ineq,
        b_ub=b_ineq,
        A_eq=A_eq,
        b_eq=b_eq,
        bounds=(0, None),
        method="highs",
    )

    if not result.success:
        raise RuntimeError(
            f"HiGHS LP failed: {result.message}"
        )

    # --------------------------------------------------
    # Reconstruct complete decision variables
    # --------------------------------------------------

    full_solution = full_initial.copy()
    full_solution[free_indices] = result.x

    arrays = []
    start = 0

    for shape, size in zip(shapes, sizes):
        arrays.append(
            full_solution[start:start + size].reshape(shape)
        )
        start += size

    q, x, inv, u = arrays

    # --------------------------------------------------
    # Calculate comparable objective components
    # --------------------------------------------------

    components = calculate_objective(
        q,
        x,
        inv,
        u,
        data,
        nonconvex_weight=0.0,
        target_utilization=0.45,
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
    }

