
import numpy as np
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    return mae, rmse, r2


def main():

    # Load original cleaned daily cash flow data
    df = pd.read_csv(
        "data/processed/cleaned_cashflow.csv"
    )

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # Match the same feature dataset and test period
    features = pd.read_csv(
        "data/processed/features.csv"
    )

    features["date"] = pd.to_datetime(features["date"])

    features = features.sort_values("date").reset_index(drop=True)

    # Test period starts after training and validation
    test_start = int(len(features) * 0.85)

    test_dates = features.iloc[test_start:]["date"]

    # Get actual values for the test period
    test_data = features.iloc[test_start:].copy()

    # Previous day's values from the original daily dataset
    previous_data = df.set_index("date")

    predictions = []

    for date in test_dates:

        previous_date = date - pd.Timedelta(days=1)

        previous_values = previous_data.loc[previous_date]

        predictions.append({
            "cash_inflow": previous_values["cash_inflow"],
            "cash_outflow": previous_values["cash_outflow"]
        })

    predictions = pd.DataFrame(predictions)

    actual_inflow = test_data["cash_inflow"].values
    actual_outflow = test_data["cash_outflow"].values

    predicted_inflow = predictions["cash_inflow"].values
    predicted_outflow = predictions["cash_outflow"].values

    actual_net = actual_inflow - actual_outflow

    predicted_net = predicted_inflow - predicted_outflow

    results = {
        "cash_inflow": calculate_metrics(
            actual_inflow,
            predicted_inflow
        ),

        "cash_outflow": calculate_metrics(
            actual_outflow,
            predicted_outflow
        ),

        "net_cashflow": calculate_metrics(
            actual_net,
            predicted_net
        )
    }

    print("\nPERSISTENCE BASELINE TEST RESULTS")
    print("=" * 45)

    for target, metrics in results.items():

        mae, rmse, r2 = metrics

        print(f"\n{target}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")


if __name__ == "__main__":
    main()
