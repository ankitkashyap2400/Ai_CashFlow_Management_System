
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.xgboost_model import build_xgboost


def train_xgboost():

    base_path = "data/processed/splits"

    X_train = pd.read_csv(f"{base_path}/X_train.csv")
    X_val = pd.read_csv(f"{base_path}/X_val.csv")

    y_train = pd.read_csv(f"{base_path}/y_train.csv")
    y_val = pd.read_csv(f"{base_path}/y_val.csv")

    targets = ["cash_inflow", "cash_outflow"]

    y_train = y_train[targets]
    y_val = y_val[targets]

    model = build_xgboost()

    print("Training XGBoost...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    actual_net = (
        y_val["cash_inflow"].values
        - y_val["cash_outflow"].values
    )

    predicted_net = (
        predictions[:, 0] - predictions[:, 1]
    )

    results = {
        "cash_inflow": (
            y_val["cash_inflow"].values,
            predictions[:, 0]
        ),
        "cash_outflow": (
            y_val["cash_outflow"].values,
            predictions[:, 1]
        ),
        "net_cashflow": (
            actual_net,
            predicted_net
        )
    }

    for target, (actual, predicted) in results.items():

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        print(f"\n{target}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")

    os.makedirs(
        "saved_models/machine_learning",
        exist_ok=True
    )

    joblib.dump(
        model,
        "saved_models/machine_learning/xgboost.pkl"
    )

    print("\nXGBoost model saved successfully!")

    return model


if __name__ == "__main__":
    train_xgboost()
