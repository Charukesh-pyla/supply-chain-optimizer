
from pathlib import Path
import json

from supply_chain_optimizer.simulation.simulator import SupplyChainSimulator
from supply_chain_optimizer.simulation.rebalanced_simulator import (
    RebalancedSupplyChainSimulator
)

root = Path("/content/supply-chain-optimizer")
output_dir = root / "artifacts" / "simulation"
output_dir.mkdir(parents=True, exist_ok=True)

# Run the original baseline.
baseline_simulator = SupplyChainSimulator(root)
baseline = baseline_simulator.run()

# Run the new transfer-enabled policy.
transfer_simulator = RebalancedSupplyChainSimulator(root)
transfer = transfer_simulator.run()

# Save transfer-enabled outputs separately.
transfer["daily"].to_csv(
    output_dir / "rebalanced_daily_metrics.csv", index=False
)

transfer["procurement"].to_csv(
    output_dir / "rebalanced_procurement.csv", index=False
)

transfer["shipments"].to_csv(
    output_dir / "rebalanced_shipments.csv", index=False
)

transfer["shortages"].to_csv(
    output_dir / "rebalanced_shortages.csv", index=False
)

transfer["transfers"].to_csv(
    output_dir / "rebalanced_transfers.csv", index=False
)

with open(
    output_dir / "rebalanced_summary.json", "w"
) as f:
    json.dump(transfer["summary"], f, indent=4)

# Display comparison.
baseline_summary = baseline["summary"]
new_summary = transfer["summary"]

print("\\n" + "=" * 65)
print("BASELINE VS TRANSFER-ENABLED POLICY")
print("=" * 65)

metrics = [
    ("Total demand", "total_demand"),
    ("Fulfilled demand", "fulfilled_demand"),
    ("Unmet demand", "unmet_demand"),
    ("Fulfilment rate", "fulfilment_rate"),
    ("Procurement cost", "total_procurement_cost"),
    ("Inbound transport cost", "total_inbound_transport_cost"),
    ("Outbound transport cost", "total_outbound_transport_cost"),
    ("Holding cost", "total_holding_cost"),
    ("Shortage cost", "total_shortage_cost"),
    ("Transfer cost", "total_transfer_cost"),
    ("Total cost", "total_cost"),
]

print(f"{'METRIC':<30}{'BASELINE':>16}{'REBALANCED':>16}")

for label, key in metrics:
    old = baseline_summary.get(key, 0.0)
    new = new_summary.get(key, 0.0)

    print(f"{label:<30}{old:>16.4f}{new:>16.4f}")

print("\\nNumber of transfers:", new_summary["warehouse_transfers"])
print("Transfer records:", len(transfer["transfers"]))

print("\\nSaved transfer-enabled outputs to:", output_dir)
