
from pathlib import Path
import pandas as pd
import scipy
import numpy as np

from scipy.optimize import minimize

root = Path("/content/supply-chain-optimizer")

print("=" * 65)
print("OPTIMIZATION ENVIRONMENT")
print("=" * 65)

print("NumPy:", np.__version__)
print("SciPy:", scipy.__version__)
print("Optimization methods available through minimize:")
print("SLSQP, L-BFGS-B, BFGS, CG, Newton-CG, trust-constr")

print("\n" + "=" * 65)
print("FORECAST DATA")
print("=" * 65)

forecast_path = (
    root / "artifacts/forecasting/future_demand_forecasts.csv"
)

forecasts = pd.read_csv(forecast_path)

print("Rows:", len(forecasts))
print("Columns:", list(forecasts.columns))
print("Stores:", forecasts["store_id"].nunique())
print("Products:", forecasts["item_id"].nunique())
print("Days:", forecasts["date"].nunique())
print("Total expected demand:", forecasts["demand_expected"].sum())

print("\n" + "=" * 65)
print("NETWORK CONFIGURATION")
print("=" * 65)

import yaml

with open(root / "configs/supply_chain.yaml") as f:
    config = yaml.safe_load(f)

print("Suppliers:", len(config["network"]["suppliers"]))
print("Warehouses:", len(config["network"]["warehouses"]))
print("Stores:", len(config["network"]["stores"]))
print("Products:", len(config["network"]["products"]))

print("\nWarehouse capacities:")
for warehouse, details in config["warehouses"].items():
    print(warehouse, details["capacity_units"])

print("\nSupplier daily capacities:")
for supplier, details in config["suppliers"].items():
    print(supplier, details["daily_capacity_units"])

print("\n" + "=" * 65)
print("BASELINE REFERENCE")
print("=" * 65)

baseline_path = (
    root / "artifacts/simulation/baseline_daily_metrics.csv"
)

baseline = pd.read_csv(baseline_path)

print("Baseline days:", len(baseline))
print("Total demand:", baseline["demand"].sum())
print("Fulfilled demand:", baseline["fulfilled_demand"].sum())
print("Unmet demand:", baseline["shortage"].sum())

print("\nOptimization environment inspection completed.")
