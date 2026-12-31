
import pandas as pd
import os
import joblib

from sklearn.preprocessing import StandardScaler


def scale_data():

    base_path = "data/processed/splits"

    # Load datasets
    X_train = pd.read_csv(f"{base_path}/X_train.csv")
    X_val = pd.read_csv(f"{base_path}/X_val.csv")
    X_test = pd.read_csv(f"{base_path}/X_test.csv")

    # Initialize scaler
    scaler = StandardScaler()

    # Fit only on training data
    X_train_scaled = scaler.fit_transform(X_train)

    # Transform validation and testing
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    # Convert back to DataFrames
    X_train_scaled = pd.DataFrame(
        X_train_scaled,
        columns=X_train.columns
    )

    X_val_scaled = pd.DataFrame(
        X_val_scaled,
        columns=X_val.columns
    )

    X_test_scaled = pd.DataFrame(
        X_test_scaled,
        columns=X_test.columns
    )

    # Save scaled datasets
    X_train_scaled.to_csv(
        f"{base_path}/X_train_scaled.csv", index=False
    )

    X_val_scaled.to_csv(
        f"{base_path}/X_val_scaled.csv", index=False
    )

    X_test_scaled.to_csv(
        f"{base_path}/X_test_scaled.csv", index=False
    )

    # Save scaler
    os.makedirs("saved_models/preprocessing", exist_ok=True)

    joblib.dump(
        scaler,
        "saved_models/preprocessing/scaler.pkl"
    )

    print("Feature scaling completed!")

    print("Training shape:", X_train_scaled.shape)
    print("Validation shape:", X_val_scaled.shape)
    print("Testing shape:", X_test_scaled.shape)

    return X_train_scaled, X_val_scaled, X_test_scaled


if __name__ == "__main__":
    scale_data()
