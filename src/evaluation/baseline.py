
import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_baseline():

    base = "data/processed/splits"

    y_train = pd.read_csv(f"{base}/y_train.csv")
    y_val = pd.read_csv(f"{base}/y_val.csv")

    for target in ["cash_inflow", "cash_outflow"]:

        actual = y_val[target].values

        # Training mean baseline
        predicted = np.full(
            len(actual),
            y_train[target].mean()
        )

        mae = mean_absolute_error(actual, predicted)

        rmse = np.sqrt(
            mean_squared_error(actual, predicted)
        )

        r2 = r2_score(actual, predicted)

        print(f"\n{target}")
        print(f"Baseline MAE: {mae:.2f}")
        print(f"Baseline RMSE: {rmse:.2f}")
        print(f"Baseline R2: {r2:.4f}")


if __name__ == "__main__":
    evaluate_baseline()
