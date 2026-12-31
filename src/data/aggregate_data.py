
import pandas as pd
import os


def aggregate_transactions(
    input_path="data/raw/transactions.csv",
    output_path="data/processed/daily_cashflow.csv"
):

    df = pd.read_csv(input_path)

    df["date"] = pd.to_datetime(df["date"])

    daily_cashflow = df.pivot_table(
        index="date",
        columns="type",
        values="amount",
        aggfunc="sum",
        fill_value=0
    ).reset_index()

    daily_cashflow.columns.name = None

    daily_cashflow = daily_cashflow.rename(
        columns={
            "Income": "cash_inflow",
            "Expense": "cash_outflow"
        }
    )

    daily_cashflow["net_cashflow"] = (
        daily_cashflow["cash_inflow"]
        - daily_cashflow["cash_outflow"]
    )

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    daily_cashflow.to_csv(
        output_path,
        index=False
    )

    print("Daily aggregation completed!")
    print("Dataset shape:", daily_cashflow.shape)
    print(daily_cashflow.head())

    return daily_cashflow


if __name__ == "__main__":
    aggregate_transactions()
