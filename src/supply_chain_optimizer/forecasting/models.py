
import lightgbm as lgb


def train_lightgbm(
    training_data,
    feature_columns,
    random_state=42,
):
    """Train a global LightGBM demand regression model.

    Validation data is deliberately not used for early stopping.
    """
    categorical_features = [
        col for col in ["store_id", "item_id", "state_id"]
        if col in feature_columns
    ]

    model = lgb.LGBMRegressor(
        objective="regression",
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=31,
        max_depth=-1,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.9,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=2,
        verbosity=-1,
        deterministic=True,
        force_col_wise=True,
    )

    model.fit(
        training_data[feature_columns],
        training_data["sales_qty"],
        categorical_feature=categorical_features,
    )

    return model
