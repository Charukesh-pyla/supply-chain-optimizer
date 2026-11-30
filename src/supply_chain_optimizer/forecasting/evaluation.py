
import numpy as np
import pandas as pd


def calculate_metrics(actual, predicted):
    """Calculate standard nonnegative-demand forecasting metrics."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if len(actual) != len(predicted):
        raise ValueError("Actual and predicted lengths differ")

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))
    denominator = np.sum(np.abs(actual))

    wape = (
        np.sum(np.abs(errors)) / denominator * 100
        if denominator > 0 else np.nan
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "WAPE_percent": float(wape),
    }


def evaluate_by_series(
    predictions: pd.DataFrame,
    prediction_column: str,
):
    """Calculate metrics overall and separately for each series."""
    required = {
        "store_id", "item_id", "actual", prediction_column
    }
    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")

    overall = calculate_metrics(
        predictions["actual"],
        predictions[prediction_column],
    )

    records = []
    for (store, item), group in predictions.groupby(
        ["store_id", "item_id"]
    ):
        metrics = calculate_metrics(
            group["actual"],
            group[prediction_column],
        )
        records.append({
            "store_id": store,
            "item_id": item,
            **metrics,
        })

    return overall, pd.DataFrame(records)
