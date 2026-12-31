
import pandas as pd
import numpy as np
import os
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.random_forest import build_random_forest

def train_random_forest():

    base_path = "data/processed/splits"

    # Load training data (unscaled for Random Forest)
    X_train = pd.read_csv(f"{base_path}/X_train.csv")
    X_val = pd.read_csv(f"{base_path}/X_val.csv")

    y_train = pd.read_csv(f"{base_path}/y_train.csv")
    y_val = pd.read_csv(f"{base_path}/y_val.csv")

    # Train on two independent targets
    target_columns = ["cash_inflow", "cash_outflow"]

    y_train = y_train[target_columns]
    y_val = y_val[target_columns]

    # Build model
    model = build_random_forest()

    # Train
    print("Training Random Forest...")

    model.fit(X_train, y_train)

    # Validation predictions
    predictions = model.predict(X_val)

    # Derive net cash flow
    actual_net = (
        y_val["cash_inflow"].values
        - y_val["cash_outflow"].values
    )

    predicted_net = (
        predictions[:, 0] - predictions[:, 1]
    )

    actual_values = {
        "cash_inflow": y_val["cash_inflow"].values,
        "cash_outflow": y_val["cash_outflow"].values,
        "net_cashflow": actual_net
    }

    predicted_values = {
        "cash_inflow": predictions[:, 0],
        "cash_outflow": predictions[:, 1],
        "net_cashflow": predicted_net
    }

    # Evaluation
    print("\nRandom Forest Validation Results")

    for target in actual_values:

        actual = actual_values[target]
        predicted = predicted_values[target]

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        print(f"\n{target}")
        print(f"MAE:  {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2:   {r2:.4f}")

    # Save model
    os.makedirs(
        "saved_models/machine_learning",
        exist_ok=True
    )

    joblib.dump(
        model,
        "saved_models/machine_learning/random_forest.pkl"
    )

    print("\nRandom Forest model saved successfully!")

    return model

if __name__ == "__main__":
    train_random_forest()