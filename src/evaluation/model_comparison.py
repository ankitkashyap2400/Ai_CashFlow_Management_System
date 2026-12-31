
import os
import pandas as pd

def main():

    results = [
        {
            "model": "Random Forest",
            "target": "cash_inflow",
            "MAE": 6452.72,
            "RMSE": 8365.30,
            "R2": 0.4167
        },
        {
            "model": "Random Forest",
            "target": "cash_outflow",
            "MAE": 5503.42,
            "RMSE": 9966.14,
            "R2": 0.3921
        },
        {
            "model": "Random Forest",
            "target": "net_cashflow",
            "MAE": 9453.38,
            "RMSE": 12634.63,
            "R2": 0.4214
        },
        {
            "model": "XGBoost",
            "target": "cash_inflow",
            "MAE": 6625.00,
            "RMSE": 8632.85,
            "R2": 0.3788
        },
        {
            "model": "XGBoost",
            "target": "cash_outflow",
            "MAE": 5996.78,
            "RMSE": 10192.05,
            "R2": 0.3643
        },
        {
            "model": "XGBoost",
            "target": "net_cashflow",
            "MAE": 9413.02,
            "RMSE": 12897.92,
            "R2": 0.3971
        },
        {
            "model": "LSTM",
            "target": "cash_inflow",
            "MAE": 7271.86,
            "RMSE": 9228.62,
            "R2": 0.2901
        },
        {
            "model": "LSTM",
            "target": "cash_outflow",
            "MAE": 5939.96,
            "RMSE": 8668.68,
            "R2": 0.5401
        },
        {
            "model": "LSTM",
            "target": "net_cashflow",
            "MAE": 9076.95,
            "RMSE": 11405.31,
            "R2": 0.5285
        },
        {
            "model": "GRU",
            "target": "cash_inflow",
            "MAE": 8558.34,
            "RMSE": 10637.79,
            "R2": 0.0568
        },
        {
            "model": "GRU",
            "target": "cash_outflow",
            "MAE": 5876.92,
            "RMSE": 8323.77,
            "R2": 0.5760
        },
        {
            "model": "GRU",
            "target": "net_cashflow",
            "MAE": 8643.93,
            "RMSE": 10781.33,
            "R2": 0.5787
        }
    ]

    df = pd.DataFrame(results)

    # Sort by target and MAE
    df = df.sort_values(
        by=["target", "MAE"]
    )

    # Display comparison
    print("\nMODEL COMPARISON REPORT")
    print("=" * 65)

    for target in df["target"].unique():

        target_df = df[df["target"] == target]

        print(f"\n{target.upper()}")
        print("-" * 65)

        print(
            target_df[
                ["model", "MAE", "RMSE", "R2"]
            ].to_string(index=False)
        )

        best_model = target_df.iloc[0]["model"]

        print(f"\nBest model based on MAE: {best_model}")

    # Save report
    os.makedirs("reports", exist_ok=True)

    output_path = "reports/model_comparison.csv"

    df.to_csv(output_path, index=False)

    print("\nComparison report saved successfully!")
    print(f"Location: {output_path}")

if __name__ == "__main__":
    main()