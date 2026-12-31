
import numpy as np
import pandas as pd
import os


def generate_transactions(
    start_date="2024-01-01",
    end_date="2025-12-31"
):

    np.random.seed(42)

    dates = pd.date_range(
        start=start_date,
        end=end_date,
        freq="D"
    )

    transactions = []

    income_categories = [
        "Sales", "Services", "Subscriptions"
    ]

    expense_categories = [
        "Rent", "Salary", "Marketing",
        "Utilities", "Operations", "Maintenance"
    ]

    payment_methods = [
        "Cash", "UPI", "Bank Transfer", "Card"
    ]

    for date in dates:

        day = date.day
        weekday = date.dayofweek
        month = date.month

        # Gradual business growth
        days_elapsed = (date - dates[0]).days
        growth_factor = 1 + (0.0005 * days_elapsed)

        # Seasonal demand
        seasonal_factor = (
            1 + 0.20 * np.sin(
                2 * np.pi * date.dayofyear / 365
            )
        )

        # Weekend sales increase
        weekend_factor = 1.25 if weekday >= 5 else 1.0

        # Daily revenue
        base_revenue = (
            45000
            * growth_factor
            * seasonal_factor
            * weekend_factor
        )

        daily_income = max(
            0,
            np.random.normal(base_revenue, 8000)
        )

        income_transactions = np.random.randint(2, 5)

        income_amounts = np.random.dirichlet(
            np.ones(income_transactions)
        ) * daily_income

        for amount in income_amounts:

            transactions.append({
                "date": date,
                "type": "Income",
                "category": np.random.choice(income_categories),
                "amount": round(amount, 2),
                "payment_method": np.random.choice(payment_methods)
            })

        # Recurring expenses
        if day == 1:
            transactions.append({
                "date": date,
                "type": "Expense",
                "category": "Rent",
                "amount": 25000,
                "payment_method": "Bank Transfer"
            })

        if day == 5:
            transactions.append({
                "date": date,
                "type": "Expense",
                "category": "Salary",
                "amount": 70000,
                "payment_method": "Bank Transfer"
            })

        # Daily operational expenses
        daily_expense = max(
            0,
            np.random.normal(18000, 3500)
        )

        transactions.append({
            "date": date,
            "type": "Expense",
            "category": np.random.choice(
                ["Marketing", "Utilities", "Operations", "Maintenance"]
            ),
            "amount": round(daily_expense, 2),
            "payment_method": np.random.choice(payment_methods)
        })

    df = pd.DataFrame(transactions)

    df["transaction_id"] = range(1, len(df) + 1)

    df = df[
        [
            "transaction_id",
            "date",
            "type",
            "category",
            "amount",
            "payment_method"
        ]
    ]

    os.makedirs("data/raw", exist_ok=True)

    df.to_csv(
        "data/raw/transactions.csv",
        index=False
    )

    print("Improved dataset generated!")
    print("Shape:", df.shape)
    print(df.head())


if __name__ == "__main__":
    generate_transactions()
