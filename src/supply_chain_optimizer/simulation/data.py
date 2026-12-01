
from pathlib import Path

import yaml
import pandas as pd


DEMAND_SCENARIOS = {
    "low": "demand_low",
    "expected": "demand_expected",
    "high": "demand_high",
}


def load_simulation_inputs(project_root, demand_scenario="expected"):
    root = Path(project_root)

    if demand_scenario not in DEMAND_SCENARIOS:
        raise ValueError(
            f"Invalid demand scenario: {demand_scenario}. "
            f"Choose from {list(DEMAND_SCENARIOS.keys())}"
        )

    config_path = root / "configs/supply_chain.yaml"
    forecast_path = (
        root / "artifacts/forecasting/future_demand_forecasts.csv"
    )

    inventory_path = root / "data/synthetic/initial_inventory.csv"
    supplier_cost_path = (
        root / "data/synthetic/supplier_product_costs.csv"
    )
    supplier_capacity_path = (
        root / "data/synthetic/supplier_capacity.csv"
    )

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    forecasts = pd.read_csv(forecast_path)
    initial_inventory = pd.read_csv(inventory_path)
    supplier_costs = pd.read_csv(supplier_cost_path)
    supplier_capacity = pd.read_csv(supplier_capacity_path)

    selected_column = DEMAND_SCENARIOS[demand_scenario]

    if selected_column not in forecasts.columns:
        raise ValueError(
            f"Forecast file is missing required column: {selected_column}"
        )

    # Keep all original forecast columns.
    # Add a common column for downstream simulation/optimization.
    forecasts["demand_selected"] = forecasts[selected_column]

    return {
        "config": config,
        "forecasts": forecasts,
        "initial_inventory": initial_inventory,
        "supplier_costs": supplier_costs,
        "supplier_capacity": supplier_capacity,
        "demand_scenario": demand_scenario,
    }


def validate_simulation_inputs(data):
    config = data["config"]
    forecasts = data["forecasts"]
    inventory = data["initial_inventory"]
    costs = data["supplier_costs"]
    capacity = data["supplier_capacity"]

    demand_scenario = data.get("demand_scenario", "expected")

    if demand_scenario not in DEMAND_SCENARIOS:
        raise ValueError(
            f"Invalid demand scenario: {demand_scenario}"
        )

    selected_column = DEMAND_SCENARIOS[demand_scenario]

    required_forecast = {
        "date",
        "item_id",
        "store_id",
        "demand_expected",
        "demand_low",
        "demand_high",
        "demand_selected",
    }

    assert required_forecast.issubset(forecasts.columns), (
        f"Missing forecast columns: "
        f"{required_forecast - set(forecasts.columns)}"
    )

    assert {
        "warehouse_id", "product_id", "initial_inventory"
    }.issubset(inventory.columns)

    assert {
        "supplier_id", "product_id", "unit_procurement_cost"
    }.issubset(costs.columns)

    assert {
        "supplier_id", "daily_capacity_units", "lead_time_days"
    }.issubset(capacity.columns)

    suppliers = config["network"]["suppliers"]
    warehouses = list(config["warehouses"].keys())
    stores = config["network"]["stores"]
    products = config["network"]["products"]

    assert set(forecasts["store_id"].unique()) == set(stores)
    assert set(forecasts["item_id"].unique()) == set(products)

    assert set(inventory["warehouse_id"].unique()) == set(warehouses)
    assert set(inventory["product_id"].unique()) == set(products)

    assert set(costs["supplier_id"].unique()) == set(suppliers)
    assert set(capacity["supplier_id"].unique()) == set(suppliers)

    # Validate all forecast scenarios.
    for column in DEMAND_SCENARIOS.values():
        assert forecasts[column].notna().all(), (
            f"Missing values in {column}"
        )
        assert (forecasts[column] >= 0).all(), (
            f"Negative values in {column}"
        )

    # Validate selected demand.
    assert forecasts["demand_selected"].notna().all()
    assert (forecasts["demand_selected"] >= 0).all()

    # Ensure selected demand matches the requested scenario.
    pd.testing.assert_series_equal(
        forecasts["demand_selected"].reset_index(drop=True),
        forecasts[selected_column].reset_index(drop=True),
        check_names=False,
    )

    assert (inventory["initial_inventory"] >= 0).all()
    assert (costs["unit_procurement_cost"] > 0).all()
    assert (capacity["daily_capacity_units"] > 0).all()
    assert (capacity["lead_time_days"] >= 0).all()

    assert not forecasts.duplicated(
        ["date", "store_id", "item_id"]
    ).any()

    assert not inventory.duplicated(
        ["warehouse_id", "product_id"]
    ).any()

    assert not costs.duplicated(
        ["supplier_id", "product_id"]
    ).any()

    assert not capacity.duplicated(["supplier_id"]).any()

    return True
