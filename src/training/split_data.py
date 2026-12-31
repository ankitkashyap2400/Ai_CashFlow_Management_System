
import pandas as pd
import os


def split_data(
    input_path="data/processed/features.csv"
):

    df = pd.read_csv(input_path)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # Target columns
    target_columns = [
        "cash_inflow",
        "cash_outflow",
        "net_cashflow"
    ]

    # Exclude date and current target values from features
    feature_columns = [
        col for col in df.columns
        if col not in ["date"] + target_columns
    ]

    X = df[feature_columns]
    y = df[target_columns]

    # Chronological split: 70 / 15 / 15
    total = len(df)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    X_train = X.iloc[:train_end]
    X_val = X.iloc[train_end:val_end]
    X_test = X.iloc[val_end:]

    y_train = y.iloc[:train_end]
    y_val = y.iloc[train_end:val_end]
    y_test = y.iloc[val_end:]

    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Testing:", X_test.shape)

    os.makedirs("data/processed/splits", exist_ok=True)

    X_train.to_csv("data/processed/splits/X_train.csv", index=False)
    X_val.to_csv("data/processed/splits/X_val.csv", index=False)
    X_test.to_csv("data/processed/splits/X_test.csv", index=False)

    y_train.to_csv("data/processed/splits/y_train.csv", index=False)
    y_val.to_csv("data/processed/splits/y_val.csv", index=False)
    y_test.to_csv("data/processed/splits/y_test.csv", index=False)

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    split_data()
