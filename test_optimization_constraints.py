
import numpy as np

from supply_chain_optimizer.optimization.data import (
    prepare_optimization_data
)

from supply_chain_optimizer.optimization.constraints import (
    calculate_arrivals,
    validate_decision_variables
)

from pathlib import Path

root = Path(__file__).resolve().parent

data = prepare_optimization_data(root, horizon_days=3)

S = len(data["suppliers"])
W = len(data["warehouses"])
R = len(data["stores"])
P = len(data["products"])
T = data["horizon_days"]

# Test solution:
# No procurement, no shipments, all demand is unmet.
# This is deliberately simple and mathematically feasible.

procurement = np.zeros((S, W, P, T))

shipments = np.zeros((W, R, P, T))

inventory = np.repeat(
    data["initial_inventory"][:, :, None],
    T,
    axis=2
)

shortage = data["demand"].transpose(1, 2, 0).copy()

report = validate_decision_variables(
    procurement=procurement,
    shipments=shipments,
    inventory=inventory,
    shortage=shortage,
    initial_inventory=data["initial_inventory"],
    demand=data["demand"],
    lead_times=data["lead_times"],
    warehouse_capacities=data["warehouse_capacities"],
    supplier_daily_capacity=data["supplier_daily_capacity"]
)

print("=" * 65)
print("MATHEMATICAL CONSTRAINT VALIDATION")
print("=" * 65)

for name, passed in report["checks"].items():
    print(f"{name:<32}: {'PASSED' if passed else 'FAILED'}")

print("\nMaximum inventory balance error:",
      report["max_inventory_balance_error"])

print("Maximum demand balance error:",
      report["max_demand_balance_error"])

print("Warehouse capacity violation:",
      report["max_warehouse_capacity_violation"])

print("Supplier capacity violation:",
      report["max_supplier_capacity_violation"])

# ---------------------------------------------------------
# 3. Independently test supplier lead-time calculations
# ---------------------------------------------------------

probe = np.zeros((S, W, P, T))

# SUP_1 has a one-day lead time.
probe[0, 0, 0, 0] = 10.0

probe_arrivals = calculate_arrivals(
    probe,
    data["lead_times"]
)

print("\n" + "=" * 65)
print("LEAD-TIME TEST")
print("=" * 65)

print("SUP_1 order on day 0:", probe[0, 0, 0, 0])
print("SUP_1 lead time:", data["lead_times"][0])
print("Arrival at WH_A on day 0:", probe_arrivals[0, 0, 0])
print("Arrival at WH_A on day 1:", probe_arrivals[0, 0, 1])

assert probe_arrivals[0, 0, 0] == 0.0
assert probe_arrivals[0, 0, 1] == 10.0

print("Lead-time validation: PASSED")

print("\nOVERALL:",
      "PASSED" if report["overall_pass"] else "FAILED")
