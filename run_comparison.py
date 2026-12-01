
from pathlib import Path

from supply_chain_optimizer.optimization.data import (
    prepare_optimization_data,
)

from supply_chain_optimizer.optimization.lp_solver import (
    solve_supply_chain_lp,
)

from supply_chain_optimizer.optimization.sparse_solver import (
    solve_supply_chain_sparse,
)

from supply_chain_optimizer.optimization.greedy_solver import (
    solve_supply_chain_greedy,
)


ROOT = Path(__file__).resolve().parent


def print_results(method, result):

    components = result["objective_components"]

    print(f"\n{method}")
    print("-" * 45)

    for key, value in components.items():
        print(f"{key}: {value:.6f}")


def main():

    print("\nPreparing optimization data...")

    data = prepare_optimization_data(
        ROOT,
        horizon_days=8,
        demand_scenario="expected",
    )

    # --------------------------------------------------
    # 1. Linear Programming
    # --------------------------------------------------

    print("\nRunning Linear Programming...")

    lp_result = solve_supply_chain_lp(data)

    print("LP completed successfully.")

    # --------------------------------------------------
    # 2. Non-Convex Optimization
    # --------------------------------------------------

    print("\nRunning Non-Convex Optimization...")

    nco_result = solve_supply_chain_sparse(
        data,
        nonconvex_weight=1.0,
        target_utilization=0.45,
        max_iterations=500,
        tolerance=1e-6,
        initial_solution=lp_result,
    )

    optimizer_result = nco_result["result"]

    print("\nNCO optimizer status:")
    print("Success:", optimizer_result.success)
    print("Message:", optimizer_result.message)
    print("Iterations:", optimizer_result.nit)

    print("\nNCO feasibility diagnostics:")
    print(
        "Maximum equality violation:",
        nco_result["max_equality_violation"],
    )
    print(
        "Maximum inequality violation:",
        nco_result["max_inequality_violation"],
    )
    print(
        "Minimum decision variable:",
        nco_result["minimum_variable"],
    )
    print("Feasible:", nco_result["feasible"])

    nco_accepted = (
        optimizer_result.success
        and nco_result["feasible"]
    )

    if nco_accepted:
        print("\nNCO solution accepted.")
    else:
        print(
            "\nWARNING: NCO solution rejected for "
            "the final comparison."
        )

    # --------------------------------------------------
    # 3. Greedy Heuristic
    # --------------------------------------------------

    print("\nRunning Greedy Heuristic...")

    greedy_result = solve_supply_chain_greedy(data)

    print("Greedy execution completed.")

    # --------------------------------------------------
    # 4. Display comparison
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("SUPPLY CHAIN OPTIMIZATION COMPARISON")
    print("=" * 65)

    print_results("LINEAR PROGRAMMING", lp_result)

    if nco_accepted:
        print_results("NON-CONVEX OPTIMIZATION", nco_result)
    else:
        print("\nNCO: Excluded because convergence or feasibility failed.")

    print_results("GREEDY HEURISTIC", greedy_result)

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
