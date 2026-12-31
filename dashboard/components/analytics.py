
import streamlit as st
import pandas as pd
import requests

API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT = 60


def fetch_summary():
    try:
        response = requests.get(
            f"{API_BASE_URL}/analytics/summary",
            timeout=API_TIMEOUT
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.error(f"Analytics API error: {error}")
        return None


def fetch_daily_data():
    try:
        response = requests.get(
            f"{API_BASE_URL}/analytics/daily",
            timeout=API_TIMEOUT
        )
        response.raise_for_status()
        return response.json()

    except requests.RequestException as error:
        st.error(f"Daily analytics API error: {error}")
        return None


def display_analytics():

    st.header("Cash Flow Analytics")

    summary = fetch_summary()

    if summary is None:
        return

    st.subheader("Financial Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Cash Inflow",
        f"₹{summary.get('total_inflow', 0):,.2f}"
    )

    col2.metric(
        "Total Cash Outflow",
        f"₹{summary.get('total_outflow', 0):,.2f}"
    )

    col3.metric(
        "Net Cash Flow",
        f"₹{summary.get('net_cashflow', 0):,.2f}"
    )

    daily_data = fetch_daily_data()

    if daily_data is None or len(daily_data) == 0:
        st.warning("No daily analytics available.")
        return

    df = pd.DataFrame(daily_data)

    st.subheader("Daily Cash Flow Trends")

    st.dataframe(df.tail(10), use_container_width=True)
