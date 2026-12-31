
import pandas as pd


def create_features(df):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Time-based features
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year"] = df["date"].dt.year
    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    target_columns = [
        "cash_inflow",
        "cash_outflow"
    ]

    # Lag features
    for col in target_columns:

        for lag in [1, 7, 14, 30]:

            df[f"{col}_lag_{lag}"] = (
                df[col].shift(lag)
            )

        # Rolling features
        for window in [7, 14, 30]:

            df[f"{col}_rolling_mean_{window}"] = (
                df[col]
                .shift(1)
                .rolling(window=window)
                .mean()
            )

            df[f"{col}_rolling_std_{window}"] = (
                df[col]
                .shift(1)
                .rolling(window=window)
                .std()
            )

    df = df.dropna().reset_index(drop=True)

    return df


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/daily_cashflow.csv"
    )

    result = create_features(df)

    result.to_csv(
        "data/processed/features.csv",
        index=False
    )

    print("Feature engineering completed!")
    print("Shape:", result.shape)
    print(result.head())


