
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# Project setup
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from supply_chain_optimizer.optimization.data import (
    prepare_optimization_data,
)
from supply_chain_optimizer.optimization.lp_solver import (
    solve_supply_chain_lp,
)
from supply_chain_optimizer.optimization.sparse_solver import (
    solve_supply_chain_sparse,
)


OUTPUT_DIR = (
    ROOT
    / "artifacts"
    / "optimization"
    / "high_demand_comparison_8day"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# Metric calculation
# --------------------------------------------------

def calculate_metrics(name, solution, data, is_nco=False):
    demand = data["demand"]
    shortage = solution["shortage"]
    inventory = solution["inventory"]

    total_demand = float(np.sum(demand))
    total_shortage = float(np.sum(shortage))
    fulfilled = total_demand - total_shortage

    fulfilment_rate = (
        fulfilled / total_demand * 100
        if total_demand > 0
        else 0.0
    )

    components = solution["objective_components"]

    operating_cost = sum([
        components["procurement_cost"],
        components["inbound_transport_cost"],
        components["outbound_transport_cost"],
        components["holding_cost"],
        components["shortage_cost"],
    ])

    capacities = np.asarray(data["warehouse_capacities"])

    # Inventory shape: warehouse x product x day
    warehouse_inventory = inventory.sum(axis=1)

    utilization = (
        warehouse_inventory / capacities[:, None]
    )

    target = 0.45

    utilization_target_mae = float(
        np.mean(np.abs(utilization - target))
    )

    metrics = {
        "solver": name,
        "demand_scenario": data["demand_scenario"],
        "horizon_days": data["horizon_days"],
        "total_demand": total_demand,
        "fulfilled_demand": float(fulfilled),
        "total_shortage": total_shortage,
        "fulfilment_rate_percent": float(fulfilment_rate),
        "operating_cost": float(operating_cost),
        "procurement_cost": components["procurement_cost"],
        "inbound_transport_cost": components[
            "inbound_transport_cost"
        ],
        "outbound_transport_cost": components[
            "outbound_transport_cost"
        ],
        "holding_cost": components["holding_cost"],
        "shortage_cost": components["shortage_cost"],
        "nonconvex_regularizer": components[
            "nonconvex_regularizer"
        ],
        "weighted_nonconvex_cost": components[
            "weighted_nonconvex_cost"
        ],
        "mean_warehouse_utilization": float(
            np.mean(utilization)
        ),
        "utilization_target_mae": utilization_target_mae,
    }

    result = solution["result"]

    metrics["solver_success"] = bool(result.success)
    metrics["solver_message"] = str(result.message)
    metrics["iterations"] = getattr(result, "nit", None)

    if is_nco:
        metrics["optimality"] = float(
            getattr(result, "optimality", np.nan)
        )
        metrics["constraint_violation"] = float(
            getattr(result, "constr_violation", np.nan)
        )
    else:
        metrics["optimality"] = None
        metrics["constraint_violation"] = None

    warehouse_rows = []

    for index, warehouse in enumerate(data["warehouses"]):
        warehouse_rows.append({
            "solver": name,
            "warehouse": warehouse,
            "mean_utilization": float(
                np.mean(utilization[index])
            ),
            "utilization_target": target,
            "absolute_target_deviation": float(
                abs(np.mean(utilization[index]) - target)
            ),
        })

    return metrics, warehouse_rows


# --------------------------------------------------
# Run experiment
# --------------------------------------------------

def main():
    print("\n" + "=" * 65)
    print("HIGH-DEMAND SCENARIO: LP vs NON-CONVEX OPTIMIZATION")
    print("=" * 65)

    print("\n[1/4] Loading 8-day high-demand optimization data...")

    data = prepare_optimization_data(
        project_root=ROOT,
        horizon_days=8,
        demand_scenario="high",
    )

    print(f"Scenario: {data['demand_scenario']}")
    print(f"Horizon: {data['horizon_days']} days")
    print(f"Total demand: {data['demand'].sum():,.2f}")
    print(f"Demand tensor shape: {data['demand'].shape}")

    # --------------------------------------------------
    # LP
    # --------------------------------------------------

    print("\n[2/4] Running Linear Programming baseline...")

    lp_solution = solve_supply_chain_lp(data)

    if not lp_solution["result"].success:
        raise RuntimeError(
            "LP failed: " + str(lp_solution["result"].message)
        )

    print("LP completed successfully.")

    # --------------------------------------------------
    # Non-convex optimization
    # --------------------------------------------------

    print("\n[3/4] Running Non-Convex Optimization...")
    print("This may take some time. Please wait.")

    nco_solution = solve_supply_chain_sparse(
        data,
        nonconvex_weight=1.0,
        target_utilization=0.45,
        max_iterations=500,
        tolerance=1e-6,
    )

    print(
        "NCO solver success:",
        nco_solution["result"].success,
    )
    print(
        "NCO solver message:",
        nco_solution["result"].message,
    )

    # --------------------------------------------------
    # Calculate and save results
    # --------------------------------------------------

    print("\n[4/4] Calculating comparison metrics...")

    lp_metrics, lp_warehouse = calculate_metrics(
        "LP",
        lp_solution,
        data,
        is_nco=False,
    )

    nco_metrics, nco_warehouse = calculate_metrics(
        "NCO",
        nco_solution,
        data,
        is_nco=True,
    )

    comparison = pd.DataFrame([
        lp_metrics,
        nco_metrics,
    ])

    warehouse_comparison = pd.DataFrame(
        lp_warehouse + nco_warehouse
    )

    comparison.to_csv(
        OUTPUT_DIR / "solver_comparison.csv",
        index=False,
    )

    warehouse_comparison.to_csv(
        OUTPUT_DIR / "warehouse_utilization.csv",
        index=False,
    )

    np.savez_compressed(
        OUTPUT_DIR / "solutions.npz",
        lp_procurement=lp_solution["procurement"],
        lp_shipments=lp_solution["shipments"],
        lp_inventory=lp_solution["inventory"],
        lp_shortage=lp_solution["shortage"],
        nco_procurement=nco_solution["procurement"],
        nco_shipments=nco_solution["shipments"],
        nco_inventory=nco_solution["inventory"],
        nco_shortage=nco_solution["shortage"],
    )

    metadata = {
        "scenario": "high",
        "horizon_days": 8,
        "total_demand": float(data["demand"].sum()),
        "nco_regularization_weight": 1.0,
        "target_utilization": 0.45,
        "comparison_directory": str(OUTPUT_DIR),
    }

    with open(OUTPUT_DIR / "experiment_metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    # --------------------------------------------------
    # Display summary
    # --------------------------------------------------

    display_columns = [
        "solver",
        "total_demand",
        "fulfilled_demand",
        "total_shortage",
        "fulfilment_rate_percent",
        "operating_cost",
        "utilization_target_mae",
        "solver_success",
    ]

    print("\n" + "=" * 65)
    print("LP vs NCO RESULTS")
    print("=" * 65)

    print(
        comparison[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\nWarehouse utilization:")
    print(
        warehouse_comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:,.4f}",
        )
    )

    print("\nResults saved to:")
    print(OUTPUT_DIR)

    print("\nGenerated files:")
    print("- solver_comparison.csv")
    print("- warehouse_utilization.csv")
    print("- solutions.npz")
    print("- experiment_metadata.json")


if __name__ == "__main__":
    main()
