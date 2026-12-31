
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import StandardScaler

def prepare_lstm_data():

    df = pd.read_csv("data/processed/features.csv")

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    target_columns = [
        "cash_inflow",
        "cash_outflow"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in ["date", "net_cashflow"]
    ]

    X = df[feature_columns].values
    y = df[target_columns].values

    total = len(df)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    # Fit scalers only on training observations
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_raw = X[:train_end]
    y_train_raw = y[:train_end]

    X_scaler.fit(X_train_raw)
    y_scaler.fit(y_train_raw)

    X_scaled = X_scaler.transform(X)
    y_scaled = y_scaler.transform(y)

    # Save scalers
    os.makedirs("saved_models/preprocessing", exist_ok=True)

    joblib.dump(
        X_scaler,
        "saved_models/preprocessing/lstm_X_scaler.pkl"
    )

    joblib.dump(
        y_scaler,
        "saved_models/preprocessing/lstm_y_scaler.pkl"
    )

    # Split target indices
    train_indices = np.arange(30, train_end)

    val_indices = np.arange(train_end, val_end)

    test_indices = np.arange(val_end, total)

    print("LSTM data preparation completed!")
    print("Total records:", total)
    print("Training targets:", len(train_indices))
    print("Validation targets:", len(val_indices))
    print("Testing targets:", len(test_indices))
    print("Input features:", len(feature_columns))

    return (
        X_scaled,
        y_scaled,
        train_indices,
        val_indices,
        test_indices,
        feature_columns
    )

if __name__ == "__main__":
    prepare_lstm_data()