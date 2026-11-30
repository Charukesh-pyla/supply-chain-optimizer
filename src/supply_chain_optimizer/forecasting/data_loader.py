
from pathlib import Path
import pandas as pd


def load_forecasting_data(project_root: str | Path):
    """Load processed M5 sales and calendar Parquet datasets."""
    root = Path(project_root)
    data_dir = root / "data/subsets/m5_small/processed"

    sales = pd.read_parquet(data_dir / "sales_enriched")
    calendar = pd.read_parquet(data_dir / "calendar")

    sales["date"] = pd.to_datetime(sales["date"])
    calendar["date"] = pd.to_datetime(calendar["date"])

    sales = sales.sort_values(
        ["store_id", "item_id", "day_index"]
    ).reset_index(drop=True)

    calendar = calendar.sort_values("day_index").reset_index(drop=True)

    required = {
        "store_id", "item_id", "sales_qty",
        "day_index", "date", "state_id"
    }
    missing = required - set(sales.columns)

    if missing:
        raise ValueError(f"Missing sales columns: {sorted(missing)}")

    if sales.duplicated(
        ["store_id", "item_id", "day_index"]
    ).any():
        raise ValueError("Duplicate store-item-day observations")

    counts = sales.groupby(
        ["store_id", "item_id"]
    )["day_index"].nunique()

    if not (counts == 1913).all():
        raise ValueError("Unexpected number of observations per series")

    return sales, calendar
