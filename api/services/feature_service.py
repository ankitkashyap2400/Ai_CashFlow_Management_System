
import pandas as pd

from sqlalchemy import func, case
from sqlalchemy.orm import Session

from api.models.transaction import Transaction
from src.preprocessing.feature_engineering import create_features


def prepare_cashflow_history(db: Session):
    """
    Retrieve and aggregate historical cash-flow data
    from PostgreSQL.
    """

    daily_data = (
        db.query(
            Transaction.date.label("date"),

            func.coalesce(
                func.sum(
                    case(
                        (Transaction.type == "Income", Transaction.amount),
                        else_=0
                    )
                ),
                0
            ).label("cash_inflow"),

            func.coalesce(
                func.sum(
                    case(
                        (Transaction.type == "Expense", Transaction.amount),
                        else_=0
                    )
                ),
                0
            ).label("cash_outflow")
        )
        .group_by(Transaction.date)
        .order_by(Transaction.date.asc())
        .all()
    )

    if not daily_data:
        raise ValueError("No transaction data found in PostgreSQL.")

    df = pd.DataFrame([
        {
            "date": row.date,
            "cash_inflow": float(row.cash_inflow),
            "cash_outflow": float(row.cash_outflow)
        }
        for row in daily_data
    ])

    df["date"] = pd.to_datetime(df["date"])

    df = (
        df.set_index("date")
        .sort_index()
        .asfreq("D", fill_value=0)
        .reset_index()
    )

    df["net_cashflow"] = (
        df["cash_inflow"] - df["cash_outflow"]
    )

    if len(df) < 60:
        raise ValueError(
            f"At least 60 calendar days are required. "
            f"Available: {len(df)}."
        )

    return df


def prepare_latest_sequence(db: Session, expected_features: int = 28):

    df = prepare_cashflow_history(db)

    feature_df = create_features(df)

    feature_columns = [
        col for col in feature_df.columns
        if col not in ["date", "net_cashflow"]
    ]

    if len(feature_columns) != expected_features:
        raise ValueError(
            f"Expected {expected_features} features, "
            f"but generated {len(feature_columns)}."
        )

    latest_features = feature_df[feature_columns].tail(30)

    if len(latest_features) != 30:
        raise ValueError(
            "Could not prepare the required 30-day sequence."
        )

    sequence = latest_features.to_numpy(dtype="float32")

    if sequence.shape != (30, expected_features):
        raise ValueError(
            f"Unexpected sequence shape: {sequence.shape}"
        )

    return sequence
