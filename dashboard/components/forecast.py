
import streamlit as st
import requests
import pandas as pd

API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT = 60


def fetch_future_forecast(forecast_days):

    try:
        response = requests.post(
            f"{API_BASE_URL}/predictions/future",
            params={"forecast_days": forecast_days},
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"Forecast API error: {error}")
        return None


def display_forecast():

    st.header("AI Cash Flow Forecast")

    forecast_days = st.selectbox(
        "Select Forecast Period",
        [7, 30],
        format_func=lambda x: f"{x} Days"
    )

    if st.button("Generate AI Forecast", type="primary"):

        result = fetch_future_forecast(forecast_days)

        if result is not None:
            st.session_state["future_forecast"] = result

    if "future_forecast" in st.session_state:

        result = st.session_state["future_forecast"]

        df = pd.DataFrame(result["predictions"])

        df["date"] = pd.to_datetime(df["date"])

        st.subheader(
            f"{result['forecast_days']}-Day Forecast Results"
        )

        total_inflow = df["cash_inflow"].sum()
        total_outflow = df["cash_outflow"].sum()
        total_net = df["net_cashflow"].sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Predicted Inflow",
            f"₹{total_inflow:,.2f}"
        )

        col2.metric(
            "Total Predicted Outflow",
            f"₹{total_outflow:,.2f}"
        )

        col3.metric(
            "Predicted Net Cash Flow",
            f"₹{total_net:,.2f}"
        )

        st.subheader("Forecast Trends")

        st.line_chart(
            df.set_index("date")[[
                "cash_inflow",
                "cash_outflow"
            ]]
        )

        st.subheader("Net Cash Flow")

        st.bar_chart(
            df.set_index("date")[["net_cashflow"]]
        )

        st.subheader("Forecast Details")

        st.dataframe(
            df,
            use_container_width=True
        )

        csv = df.to_csv(index=False).encode("utf-8")

        st.download_button(
            "Download Forecast CSV",
            data=csv,
            file_name="cashflow_forecast.csv",
            mime="text/csv"
        )
