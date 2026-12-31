
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# Project paths
SPLIT_DIR = "data/processed/splits"
MODEL_DIR = "saved_models/machine_learning"


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


def evaluate_model(model, model_name, X_test, y_test):

    predictions = model.predict(X_test)

    # Multi-output predictions
    predicted_inflow = predictions[:, 0]
    predicted_outflow = predictions[:, 1]

    actual_inflow = y_test["cash_inflow"].values
    actual_outflow = y_test["cash_outflow"].values

    # Derive net cash flow
    predicted_net = predicted_inflow - predicted_outflow
    actual_net = actual_inflow - actual_outflow

    results = {
        "cash_inflow": calculate_metrics(
            actual_inflow, predicted_inflow
        ),
        "cash_outflow": calculate_metrics(
            actual_outflow, predicted_outflow
        ),
        "net_cashflow": calculate_metrics(
            actual_net, predicted_net
        )
    }

    print(f"\n{'=' * 45}")
    print(f"{model_name} TEST RESULTS")
    print("=" * 45)

    for target, metrics in results.items():
        mae, rmse, r2 = metrics

        print(f"\n{target}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")

    return results


def main():

    # Load test data
    X_test = pd.read_csv(
        os.path.join(SPLIT_DIR, "X_test.csv")
    )

    y_test = pd.read_csv(
        os.path.join(SPLIT_DIR, "y_test.csv")
    )

    # Ensure target columns are in the expected order
    y_test = y_test[["cash_inflow", "cash_outflow"]]

    # Load saved models
    random_forest = joblib.load(
        os.path.join(MODEL_DIR, "random_forest.pkl")
    )

    xgboost = joblib.load(
        os.path.join(MODEL_DIR, "xgboost.pkl")
    )

    # Evaluate
    evaluate_model(
        random_forest,
        "Random Forest",
        X_test,
        y_test
    )

    evaluate_model(
        xgboost,
        "XGBoost",
        X_test,
        y_test
    )


if __name__ == "__main__":
    main()
