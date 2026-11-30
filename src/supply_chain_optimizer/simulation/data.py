
from pathlib import Path
import yaml
import pandas as pd


def load_simulation_inputs(project_root):
    root = Path(project_root)

    config_path = root / "configs/supply_chain.yaml"
    forecast_path = root / "artifacts/forecasting/future_demand_forecasts.csv"

    inventory_path = root / "data/synthetic/initial_inventory.csv"
    supplier_cost_path = root / "data/synthetic/supplier_product_costs.csv"
    supplier_capacity_path = root / "data/synthetic/supplier_capacity.csv"

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    forecasts = pd.read_csv(forecast_path)
    initial_inventory = pd.read_csv(inventory_path)
    supplier_costs = pd.read_csv(supplier_cost_path)
    supplier_capacity = pd.read_csv(supplier_capacity_path)

    return {
        "config": config,
        "forecasts": forecasts,
        "initial_inventory": initial_inventory,
        "supplier_costs": supplier_costs,
        "supplier_capacity": supplier_capacity,
    }


def validate_simulation_inputs(data):
    config = data["config"]
    forecasts = data["forecasts"]
    inventory = data["initial_inventory"]
    costs = data["supplier_costs"]
    capacity = data["supplier_capacity"]

    required_forecast = {
        "date", "item_id", "store_id", "demand_expected"
    }

    assert required_forecast.issubset(forecasts.columns), (
        f"Missing forecast columns: {required_forecast - set(forecasts.columns)}"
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

    assert forecasts["demand_expected"].notna().all()
    assert (forecasts["demand_expected"] >= 0).all()
    assert (inventory["initial_inventory"] >= 0).all()
    assert (costs["unit_procurement_cost"] > 0).all()
    assert (capacity["daily_capacity_units"] > 0).all()
    assert (capacity["lead_time_days"] >= 0).all()

    assert not forecasts.duplicated(["date", "store_id", "item_id"]).any()
    assert not inventory.duplicated(["warehouse_id", "product_id"]).any()
    assert not costs.duplicated(["supplier_id", "product_id"]).any()
    assert not capacity.duplicated(["supplier_id"]).any()

    return True
