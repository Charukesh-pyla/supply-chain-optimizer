
import numpy as np
import pandas as pd

from .features import LAGS, ROLLING_WINDOWS


def _make_feature_row(
    history,
    metadata,
    calendar_row,
    forecast_day,
    category_levels,
):
    """Build one forecast-day feature row using past values only."""

    row = {
        **metadata,
        "day_index": int(forecast_day),
        "wday": int(calendar_row["wday"]),
        "month": int(calendar_row["month"]),
    }

    for lag in LAGS:
        row[f"lag_{lag}"] = float(history[-lag])

    for window in ROLLING_WINDOWS:
        recent = np.asarray(history[-window:], dtype=float)

        row[f"rolling_mean_{window}"] = float(np.mean(recent))
        row[f"rolling_std_{window}"] = float(
            np.std(recent, ddof=1)
        )

    row["month_sin"] = np.sin(
        2 * np.pi * row["month"] / 12
    )

    row["month_cos"] = np.cos(
        2 * np.pi * row["month"] / 12
    )

    row["event_flag"] = int(
        pd.notna(calendar_row.get("event_name_1"))
        or pd.notna(calendar_row.get("event_name_2"))
    )

    snap_column = f"snap_{metadata['state_id']}"
    snap_value = calendar_row.get(snap_column, 0)

    row["snap"] = (
        int(snap_value) if pd.notna(snap_value) else 0
    )

    # Keep categorical values as ordinary scalars here.
    # Encoding is performed after all feature rows are assembled.

    return row


def recursive_forecast(
    sales,
    calendar,
    start_day,
    end_day,
    model=None,
    feature_columns=None,
    history_end=None,
):
    """Forecast all series recursively without validation leakage."""

    if history_end is None:
        history_end = start_day - 1

    if history_end != start_day - 1:
        raise ValueError(
            "History must end immediately before forecast start"
        )

    if history_end < 28:
        raise ValueError(
            "At least 28 historical days are required"
        )

    if end_day < start_day:
        raise ValueError("end_day must be >= start_day")

    if model is not None and not feature_columns:
        raise ValueError(
            "feature_columns are required with a model"
        )

    history_data = sales[
        sales["day_index"] <= history_end
    ].copy()

    histories = {}
    metadata = {}

    for (store, item), group in history_data.groupby(
        ["store_id", "item_id"],
        sort=True,
    ):
        group = group.sort_values("day_index")
        key = (store, item)

        values = group["sales_qty"].astype(float).tolist()

        if len(values) != history_end:
            raise ValueError(
                f"Incomplete history for {key}: {len(values)}"
            )

        histories[key] = values

        last = group.iloc[-1]

        metadata[key] = {
            "store_id": store,
            "item_id": item,
            "state_id": last["state_id"],
        }

    categorical_columns = [
        "store_id",
        "item_id",
        "state_id",
    ]

    if model is not None:
        saved_categories = model.booster_.pandas_categorical

        if (
            saved_categories is None
            or len(saved_categories) != len(categorical_columns)
        ):
            raise ValueError(
                "Could not retrieve expected categorical definitions "
                "from the trained LightGBM model."
            )

        category_levels = {
            column: categories
            for column, categories in zip(
                categorical_columns,
                saved_categories,
            )
        }

    else:
        category_levels = {
            column: sorted(
                sales[column].dropna().unique().tolist()
            )
            for column in categorical_columns
        }

    calendar_lookup = calendar.set_index("day_index")

    output = []

    for day in range(start_day, end_day + 1):

        if day not in calendar_lookup.index:
            raise ValueError(
                f"Calendar missing day_index {day}"
            )

        cal = calendar_lookup.loc[day]

        if isinstance(cal, pd.DataFrame):
            raise ValueError(
                f"Duplicate calendar entry for day {day}"
            )

        keys = sorted(histories)

        if model is None:

            predictions = np.array([
                max(0.0, float(histories[key][-7]))
                for key in keys
            ])

        else:

            rows = [
                _make_feature_row(
                    histories[key],
                    metadata[key],
                    cal,
                    day,
                    category_levels,
                )
                for key in keys
            ]

            feature_frame = pd.DataFrame(rows)

            model_input = feature_frame[
                feature_columns
            ].copy()

            # Convert categorical values to the exact integer
            # codes used by the trained LightGBM model.
            for column in categorical_columns:

                if column not in model_input.columns:
                    raise ValueError(
                        f"Missing categorical feature: {column}"
                    )

                categorical_values = pd.Categorical(
                    feature_frame[column].tolist(),
                    categories=list(category_levels[column]),
                )

                codes = categorical_values.codes

                if (codes < 0).any():
                    unknown = feature_frame.loc[
                        codes < 0, column
                    ].unique().tolist()

                    raise ValueError(
                        f"Unknown categories in {column}: {unknown}"
                    )

                model_input[column] = codes.astype("int32")

            # Native Booster prediction bypasses the sklearn
            # wrapper's pandas categorical metadata comparison.
            predictions = np.maximum(
                model.booster_.predict(
                    model_input.to_numpy(dtype=np.float64)
                ),
                0.0,
            )

        for key, prediction in zip(keys, predictions):

            histories[key].append(float(prediction))

            output.append({
                "store_id": key[0],
                "item_id": key[1],
                "day_index": day,
                "date": cal["date"],
                "prediction": float(prediction),
            })

    return pd.DataFrame(output)
