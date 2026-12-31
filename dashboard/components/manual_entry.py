import streamlit as st

from api.services.manual_entry_service import (
    save_manual_transactions_to_api
)


def save_manual_entries_button(edited_df):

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