
import numpy as np
import pandas as pd

LAGS = [1, 7, 14, 28]
ROLLING_WINDOWS = [7, 28]

SERIES_CATEGORICALS = [
    "store_id", "item_id", "state_id"
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar features using information known in advance."""
    result = df.copy()

    result["month_sin"] = np.sin(
        2 * np.pi * result["month"] / 12
    )
    result["month_cos"] = np.cos(
        2 * np.pi * result["month"] / 12
    )

    result["event_flag"] = (
        result["event_name_1"].notna()
        | result["event_name_2"].notna()
    ).astype("int8")

    # Select the SNAP indicator corresponding to the store's state.
    snap_map = {
        "CA": "snap_CA",
        "TX": "snap_TX",
        "WI": "snap_WI",
    }

    result["snap"] = 0
    for state, column in snap_map.items():
        if column in result.columns:
            mask = result["state_id"] == state
            result.loc[mask, "snap"] = (
                result.loc[mask, column].fillna(0)
            )

    return result


def build_training_features(
    sales: pd.DataFrame,
    train_end: int
) -> pd.DataFrame:
    """Build strictly past-dependent features for supervised training."""
    df = sales.copy()
    df = df.sort_values(
        ["store_id", "item_id", "day_index"]
    ).reset_index(drop=True)

    grouped = df.groupby(
        ["store_id", "item_id"],
        sort=False
    )["sales_qty"]

    for lag in LAGS:
        df[f"lag_{lag}"] = grouped.shift(lag)

    for window in ROLLING_WINDOWS:
        df[f"rolling_mean_{window}"] = (
            df.groupby(["store_id", "item_id"], sort=False)["sales_qty"]
            .transform(
                lambda s: s.shift(1).rolling(
                    window, min_periods=window
                ).mean()
            )
        )

        df[f"rolling_std_{window}"] = (
            df.groupby(["store_id", "item_id"], sort=False)["sales_qty"]
            .transform(
                lambda s: s.shift(1).rolling(
                    window, min_periods=window
                ).std()
            )
        )

    df = add_calendar_features(df)

    df["wday"] = df["wday"].astype("int8")
    df["month"] = df["month"].astype("int8")
    df["day_index"] = df["day_index"].astype("int32")

    df = df[df["day_index"] <= train_end].copy()

    feature_columns = (
        [f"lag_{lag}" for lag in LAGS]
        + [
            f"rolling_mean_{w}" for w in ROLLING_WINDOWS
        ]
        + [
            f"rolling_std_{w}" for w in ROLLING_WINDOWS
        ]
        + [
            "day_index", "wday", "month",
            "month_sin", "month_cos", "event_flag", "snap",
            *SERIES_CATEGORICALS,
        ]
    )

    df = df.dropna(subset=feature_columns).reset_index(drop=True)

    for column in SERIES_CATEGORICALS:
        df[column] = df[column].astype("category")

    return df, feature_columns
