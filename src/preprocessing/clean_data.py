
import pandas as pd


def clean_data(df):

    df = df.copy()

    # Convert date column
    df["date"] = pd.to_datetime(df["date"])

    # Sort chronologically
    df = df.sort_values("date")

    # Remove duplicate dates
    df = df.drop_duplicates(subset=["date"])

    # Handle missing values
    numeric_columns = [
        "cash_inflow",
        "cash_outflow",
        "net_cashflow"
    ]

    df[numeric_columns] = df[numeric_columns].fillna(0)

    # Validate amounts
    if (df["cash_inflow"] < 0).any():
        raise ValueError("Negative cash inflow detected")

    if (df["cash_outflow"] < 0).any():
        raise ValueError("Negative cash outflow detected")

    # Recalculate net cash flow
    df["net_cashflow"] = (
        df["cash_inflow"] - df["cash_outflow"]
    )

    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":

    df = pd.read_csv(
        "data/processed/daily_cashflow.csv"
    )

    cleaned_df = clean_data(df)

    cleaned_df.to_csv(
        "data/processed/cleaned_cashflow.csv",
        index=False
    )

    print("Data cleaning completed!")
    print("Shape:", cleaned_df.shape)
    print(cleaned_df.head())
