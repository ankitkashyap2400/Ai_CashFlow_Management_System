
import requests

API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT = 60


def save_manual_transactions_to_api(df):
    saved_count = 0

    try:
        for _, row in df.iterrows():

            transactions = []

            if row["cash_inflow"] > 0:
                transactions.append({
                    "date": str(row["date"]),
                    "type": "Income",
                    "amount": float(row["cash_inflow"]),
                    "category": "Manual Entry",
                    "payment_method": "Other"
                })

            if row["cash_outflow"] > 0:
                transactions.append({
                    "date": str(row["date"]),
                    "type": "Expense",
                    "amount": float(row["cash_outflow"]),
                    "category": "Manual Entry",
                    "payment_method": "Other"
                })

            for transaction in transactions:
                response = requests.post(
                    f"{API_BASE_URL}/transactions/",
                    json=transaction,
                    timeout=API_TIMEOUT
                )

                response.raise_for_status()
                saved_count += 1

        return saved_count

    except requests.RequestException as error:
        raise RuntimeError(
            f"Manual transaction upload failed: {error}"
        ) from error

import streamlit as st

from api.services.manual_entry_service import (
    save_manual_transactions_to_api
)


def render_manual_entry_save_button(edited_df):

    if edited_df is not None and not edited_df.empty:

        if st.button("Save Manual Entries to PostgreSQL"):

            try:
                saved_count = save_manual_transactions_to_api(
                    edited_df
                )

                st.success(
                    f"{saved_count} transactions saved successfully!"
                )

            except RuntimeError as error:
                st.error(str(error))
