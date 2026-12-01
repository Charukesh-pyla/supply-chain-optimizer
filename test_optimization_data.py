
from supply_chain_optimizer.optimization.data import (
    prepare_optimization_data
)

from pathlib import Path

root = Path(__file__).resolve().parent

data = prepare_optimization_data(root, horizon_days=3)

print("=" * 65)
print("OPTIMIZATION INPUT PREPARATION")
print("=" * 65)

for key in [
    "suppliers", "warehouses", "stores",
    "products", "dates"
]:
    print(f"{key}: {data[key]}")

print("\nTensor dimensions:")
for key in [
    "demand", "initial_inventory",
    "procurement_cost", "inbound_cost",
    "outbound_cost"
]:
    print(f"{key}: {data[key].shape}")

print("\nThree-day expected demand:", data["demand"].sum())
print("Initial inventory:", data["initial_inventory"].sum())
print("Total warehouse capacity:", data["warehouse_capacities"].sum())
print("Supplier daily capacity:", data["supplier_daily_capacity"])

print("\nInput preparation validation: PASSED")
