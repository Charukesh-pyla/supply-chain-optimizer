
from pathlib import Path

import yaml
import pandas as pd
import numpy as np


DEMAND_SCENARIOS = {
    "low": "demand_low",
    "expected": "demand_expected",
    "high": "demand_high",
}


def prepare_optimization_data(
    project_root,
    horizon_days=3,
    demand_scenario="expected",
):
    root = Path(project_root)

    if horizon_days < 1:
        raise ValueError("horizon_days must be at least 1")

    if demand_scenario not in DEMAND_SCENARIOS:
        raise ValueError(
            f"Invalid demand scenario: {demand_scenario}. "
            f"Choose from {list(DEMAND_SCENARIOS.keys())}"
        )

    selected_column = DEMAND_SCENARIOS[demand_scenario]

    # Load configuration and operational inputs.
    with open(root / "configs/supply_chain.yaml") as f:
        config = yaml.safe_load(f)

    forecasts = pd.read_csv(
        root / "artifacts/forecasting/future_demand_forecasts.csv"
    )

    initial_inventory = pd.read_csv(
        root / "data/synthetic/initial_inventory.csv"
    )

    supplier_costs = pd.read_csv(
        root / "data/synthetic/supplier_product_costs.csv"
    )

    supplier_capacity = pd.read_csv(
        root / "data/synthetic/supplier_capacity.csv"
    )

    # Validate forecast columns.
    required_columns = {
        "date",
        "store_id",
        "item_id",
        selected_column,
    }

    missing_columns = required_columns - set(forecasts.columns)

    if missing_columns:
        raise ValueError(
            f"Forecast file is missing columns: {missing_columns}"
        )

    # Network dimensions.
    suppliers = config["network"]["suppliers"]
    warehouses = list(config["warehouses"].keys())
    stores = config["network"]["stores"]
    products = config["network"]["products"]

    # Select planning horizon.
    forecasts["date"] = forecasts["date"].astype(str)

    dates = sorted(forecasts["date"].unique())

    if horizon_days > len(dates):
        raise ValueError(
            "Requested horizon exceeds available forecast days"
        )

    dates = dates[:horizon_days]

    forecasts = forecasts[
        forecasts["date"].isin(dates)
    ].copy()

    # Validate selected demand values.
    if forecasts[selected_column].isna().any():
        raise ValueError(
            f"Missing values found in {selected_column}"
        )

    if (forecasts[selected_column] < 0).any():
        raise ValueError(
            f"Negative values found in {selected_column}"
        )

    # Demand tensor: day x store x product.
    demand = np.zeros(
        (horizon_days, len(stores), len(products)),
        dtype=float,
    )

    store_index = {v: i for i, v in enumerate(stores)}
    product_index = {v: i for i, v in enumerate(products)}
    date_index = {v: i for i, v in enumerate(dates)}

    for row in forecasts.itertuples():

        t = date_index[str(row.date)]
        r = store_index[row.store_id]
        p = product_index[row.item_id]

        demand[t, r, p] = float(
            getattr(row, selected_column)
        )

    # Initial inventory tensor: warehouse x product.
    inventory = np.zeros(
        (len(warehouses), len(products)),
        dtype=float,
    )

    warehouse_index = {v: i for i, v in enumerate(warehouses)}

    for row in initial_inventory.itertuples():

        w = warehouse_index[row.warehouse_id]
        p = product_index[row.product_id]

        inventory[w, p] = float(row.initial_inventory)

    # Supplier lead times and capacities.
    supplier_capacity = supplier_capacity.set_index("supplier_id")

    lead_times = np.array([
        int(supplier_capacity.loc[s, "lead_time_days"])
        for s in suppliers
    ])

    daily_supplier_capacity = np.array([
        float(supplier_capacity.loc[s, "daily_capacity_units"])
        for s in suppliers
    ])

    # Warehouse capacities.
    warehouse_capacities = np.array([
        float(config["warehouses"][w]["capacity_units"])
        for w in warehouses
    ])

    # Procurement costs: supplier x product.
    procurement_cost = np.zeros(
        (len(suppliers), len(products))
    )

    supplier_costs = supplier_costs.set_index(
        ["supplier_id", "product_id"]
    )

    for s, supplier in enumerate(suppliers):
        for p, product in enumerate(products):

            procurement_cost[s, p] = float(
                supplier_costs.loc[
                    (supplier, product),
                    "unit_procurement_cost",
                ]
            )

    # Inbound costs: supplier x warehouse.
    inbound_cost = np.array([
        [
            float(
                config["transportation"]
                ["supplier_to_warehouse_cost_per_unit"][s][w]
            )
            for w in warehouses
        ]
        for s in suppliers
    ])

    # Outbound costs: warehouse x store.
    outbound_cost = np.array([
        [
            float(
                config["transportation"]
                ["warehouse_to_store_cost_per_unit"][w][r]
            )
            for r in stores
        ]
        for w in warehouses
    ])

    data = {
        "suppliers": suppliers,
        "warehouses": warehouses,
        "stores": stores,
        "products": products,
        "dates": dates,
        "horizon_days": horizon_days,
        "demand": demand,
        "demand_scenario": demand_scenario,
        "initial_inventory": inventory,
        "lead_times": lead_times,
        "supplier_daily_capacity": daily_supplier_capacity,
        "warehouse_capacities": warehouse_capacities,
        "procurement_cost": procurement_cost,
        "inbound_cost": inbound_cost,
        "outbound_cost": outbound_cost,
        "holding_cost": float(
            config["costs"]["daily_storage_cost_per_unit"]
        ),
        "shortage_penalty": float(
            config["costs"]["shortage_penalty_per_unit"]
        ),
    }

    # Basic dimensional and value checks.
    assert demand.shape == (
        horizon_days,
        len(stores),
        len(products),
    )

    assert inventory.shape == (
        len(warehouses),
        len(products),
    )

    assert np.all(demand >= 0)
    assert np.all(inventory >= 0)
    assert np.all(warehouse_capacities > 0)
    assert np.all(daily_supplier_capacity > 0)

    return data
