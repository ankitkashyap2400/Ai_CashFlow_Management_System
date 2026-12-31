import requests
import sys
from pathlib import Path
from datetime import date, timedelta

from components.forecast import display_forecast
from components.analytics import display_analytics
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import joblib
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
from dashboard.components.manual_entry import (
    save_manual_entries_button
)
from api.services.manual_entry_service import (
    save_manual_transactions_to_api
)
API_BASE_URL = "http://127.0.0.1:8000"
API_TIMEOUT = 60
# =====================================================
# 1. PROJECT CONFIGURATION
# =====================================================

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.models.gru import CashFlowGRU
from src.preprocessing.feature_engineering import create_features



MODEL_PATH = ROOT_DIR / "saved_models/deep_learning/best_gru.pth"
X_SCALER_PATH = ROOT_DIR / "saved_models/preprocessing/lstm_X_scaler.pkl"
Y_SCALER_PATH = ROOT_DIR / "saved_models/preprocessing/lstm_y_scaler.pkl"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")




from dashboard.components.manual_entry import (
    save_manual_entries_button
)
# =====================================================
# 2. STREAMLIT CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Cash Flow Prediction",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)








# =====================================================
# FASTAPI CONFIGURATION
# =====================================================

API_BASE_URL = "http://127.0.0.1:8000"

API_TIMEOUT = 60
# =====================================================
# 3. CUSTOM BACKGROUND
# =====================================================

st.markdown("""
<style>

.stApp {
    background:
        radial-gradient(
            circle at 10% 10%,
            rgba(37, 99, 235, 0.20),
            transparent 35%
        ),
        radial-gradient(
            circle at 90% 80%,
            rgba(6, 182, 212, 0.15),
            transparent 35%
        ),
        linear-gradient(
            135deg,
            #080f1f,
            #101b32,
            #0b1730
        );
    color: #f8fafc;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1 {
    color: #67e8f9 !important;
    font-size: 38px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stSidebar"] {
    background: linear-gradient(
        180deg,
        #080f1f,
        #14213d
    );
    border-right: 1px solid #1e3a5f;
}

[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(30, 41, 59, 0.95),
        rgba(15, 23, 42, 0.95)
    );
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 16px;
    padding: 20px;
    box-shadow: 0 8px 25px rgba(0,0,0,0.25);
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-weight: 700;
}

.stButton > button {
    background: linear-gradient(
        90deg,
        #2563eb,
        #0891b2
    );
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700;
}

.stButton > button:hover {
    box-shadow: 0 5px 20px rgba(6,182,212,0.3);
}

[data-testid="stFileUploader"] {
    background: rgba(30, 41, 59, 0.6);
    border: 1px dashed #38bdf8;
    border-radius: 14px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 12px;
}

hr {
    border-color: #334155;
}

.stDownloadButton > button {
    background: #0f766e;
    color: white !important;
    border-radius: 10px;
    border: none;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# 4. HEADER
# =====================================================

st.title("💰 AI Cash Flow Prediction System")

st.markdown("""
Predict future cash inflows, cash outflows and net cash flow
using a trained PyTorch GRU model.

Upload your financial data or enter it manually.
""")

st.divider()

# =====================================================
# 5. LOAD TRAINED MODEL
# =====================================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError("GRU model not found.")

    x_scaler = joblib.load(X_SCALER_PATH)
    y_scaler = joblib.load(Y_SCALER_PATH)

    model = CashFlowGRU(
        input_size=28,
        hidden_size=64,
        num_layers=2,
        output_size=2
    ).to(DEVICE)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)
    model.eval()

    return model, x_scaler, y_scaler

# =====================================================
# 6. PREPARE DAILY DATA
# =====================================================

def prepare_daily_data(df):

    df = df.copy()

    required = [
        "date",
        "cash_inflow",
        "cash_outflow"
    ]

    if not all(col in df.columns for col in required):
        raise ValueError(
            "Required columns: date, cash_inflow, cash_outflow"
        )

    df["date"] = pd.to_datetime(
        df["date"], errors="coerce"
    ).dt.normalize()

    df["cash_inflow"] = pd.to_numeric(
        df["cash_inflow"], errors="coerce"
    )

    df["cash_outflow"] = pd.to_numeric(
        df["cash_outflow"], errors="coerce"
    )

    if df[required].isna().any().any():
        raise ValueError("Invalid or missing financial data.")

    if (df[["cash_inflow", "cash_outflow"]] < 0).any().any():
        raise ValueError("Amounts cannot be negative.")

    df = df.groupby("date", as_index=False).agg(
        cash_inflow=("cash_inflow", "sum"),
        cash_outflow=("cash_outflow", "sum")
    )

    df = df.sort_values("date")

    df = (
        df.set_index("date")
        .asfreq("D", fill_value=0)
        .reset_index()
    )

    df["net_cashflow"] = (
        df["cash_inflow"] - df["cash_outflow"]
    )

    return df

# =====================================================
# 7. CSV PROCESSING
# =====================================================

def process_uploaded_csv(uploaded_file):

    df = pd.read_csv(uploaded_file)

    df.columns = df.columns.str.strip().str.lower()

    # Daily cash flow CSV
    if {
        "date", "cash_inflow", "cash_outflow"
    }.issubset(df.columns):

        return prepare_daily_data(df)

    # Transaction-level CSV
    if {
        "date", "type", "amount"
    }.issubset(df.columns):

        df["date"] = pd.to_datetime(
            df["date"], errors="coerce"
        ).dt.normalize()

        df["amount"] = pd.to_numeric(
            df["amount"], errors="coerce"
        )

        df["type"] = (
            df["type"].astype(str).str.strip().str.lower()
        )

        if df[["date", "amount"]].isna().any().any():
            raise ValueError("Invalid transaction data.")

        if (df["amount"] < 0).any():
            raise ValueError("Amounts cannot be negative.")

        income_types = ["income", "inflow", "credit"]
        expense_types = ["expense", "outflow", "debit"]

        valid_types = income_types + expense_types

        unknown = set(df["type"]) - set(valid_types)

        if unknown:
            raise ValueError(
                f"Unknown transaction types: {unknown}"
            )

        df["cash_inflow"] = np.where(
            df["type"].isin(income_types),
            df["amount"],
            0
        )

        df["cash_outflow"] = np.where(
            df["type"].isin(expense_types),
            df["amount"],
            0
        )

        daily = df.groupby("date", as_index=False).agg(
            cash_inflow=("cash_inflow", "sum"),
            cash_outflow=("cash_outflow", "sum")
        )

        return prepare_daily_data(daily)

    raise ValueError("Unsupported CSV format.")

# =====================================================
# 8. MANUAL DATA ENTRY
# =====================================================

def manual_data_entry():

    st.subheader("Enter Daily Financial Data")

    number_of_days = st.number_input(
        "Number of historical days",
        min_value=60,
        max_value=365,
        value=60,
        step=1
    )

    end_date = st.date_input(
        "Last historical date",
        value=date.today() - timedelta(days=1)
    )

    dates = pd.date_range(
        end=end_date,
        periods=int(number_of_days),
        freq="D"
    )

    manual_df = pd.DataFrame({
        "date": dates,
        "cash_inflow": [0.0] * int(number_of_days),
        "cash_outflow": [0.0] * int(number_of_days)
    })

    st.info(
        "Enter daily financial values in the editable table."
    )

    edited_df = st.data_editor(
        manual_df,
        use_container_width=True,
        num_rows="dynamic",
        key="manual_editor",
        column_config={
            "date": st.column_config.DateColumn(
                "Date",
                disabled=True
            ),
            "cash_inflow": st.column_config.NumberColumn(
                "Cash Inflow (₹)",
                min_value=0.0
            ),
            "cash_outflow": st.column_config.NumberColumn(
                "Cash Outflow (₹)",
                min_value=0.0
            )
        }
    )

    return edited_df

# =====================================================
# 9. GRU FORECASTING
# =====================================================

def generate_forecast(
    history,
    forecast_days,
    model,
    x_scaler,
    y_scaler
):

    history = history.copy()
    predictions = []

    for _ in range(forecast_days):

        feature_df = create_features(history)

        feature_columns = [
            col for col in feature_df.columns
            if col not in ["date", "net_cashflow"]
        ]

        if len(feature_columns) != 28:
            raise ValueError(
                f"Expected 28 features, found {len(feature_columns)}."
            )

        X = feature_df[feature_columns].values

        if len(X) < 30:
            raise ValueError("Insufficient feature rows.")

        last_sequence = X[-30:]

        scaled_sequence = x_scaler.transform(last_sequence)

        tensor = torch.tensor(
            scaled_sequence,
            dtype=torch.float32
        ).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            prediction = model(tensor).cpu().numpy()

        prediction = prediction.reshape(1, -1)

        prediction = y_scaler.inverse_transform(prediction)[0]

        inflow = max(0, float(prediction[0]))
        outflow = max(0, float(prediction[1]))

        net = inflow - outflow

        next_date = (
            history["date"].max() + pd.Timedelta(days=1)
        )

        new_row = pd.DataFrame([{
            "date": next_date,
            "cash_inflow": inflow,
            "cash_outflow": outflow,
            "net_cashflow": net
        }])

        predictions.append(new_row)

        history = pd.concat(
            [history, new_row],
            ignore_index=True
        )

    return pd.concat(predictions, ignore_index=True)

# =====================================================
# 10. SIDEBAR
# =====================================================

st.sidebar.title("Navigation")

input_method = st.sidebar.radio(
    "Select Input Method",
    ["Upload CSV", "Manual Entry"]
)

st.sidebar.divider()

forecast_days = st.sidebar.selectbox(
    "Forecast Period",
    [7, 30]
)

st.sidebar.info("""
Model: PyTorch GRU

Sequence Length: 30 days

Input Features: 28

Prediction Targets: Inflow and Outflow
""")

# =====================================================
# 11. USER INPUT
# =====================================================

historical_data = None

if input_method == "Upload CSV":

    st.subheader("📂 Upload Financial Data")

    st.write(
        "Upload daily cash-flow data or transaction-level CSV."
    )

    uploaded_file = st.file_uploader(
        "Choose CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            historical_data = process_uploaded_csv(
                uploaded_file
            )

            st.session_state["historical_data"] = historical_data

            st.success("CSV processed successfully!")

        except Exception as error:
            st.error(f"Data processing error: {error}")


elif input_method == "Manual Entry":

    edited_df = manual_data_entry()

    if st.button("Process Financial Data", type="primary"):

        try:

            historical_data = prepare_daily_data(edited_df)

            if len(historical_data) < 60:
                raise ValueError(
                    "At least 60 days are required."
                )

            st.session_state["historical_data"] = historical_data

            st.success("Manual data processed successfully!")

        except Exception as error:
            st.error(str(error))

    if "historical_data" in st.session_state:
        historical_data = st.session_state["historical_data"]

# =====================================================
# 12. HISTORICAL SUMMARY
# =====================================================

if historical_data is not None:

    if len(historical_data) < 60:

        st.error("Please provide at least 60 days of data.")

    else:

        st.divider()
        st.header("Historical Cash Flow Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Cash Inflow",
            f"₹{historical_data['cash_inflow'].sum():,.2f}"
        )

        col2.metric(
            "Total Cash Outflow",
            f"₹{historical_data['cash_outflow'].sum():,.2f}"
        )

        col3.metric(
            "Net Cash Flow",
            f"₹{historical_data['net_cashflow'].sum():,.2f}"
        )

        st.subheader("Historical Data")

        st.dataframe(
            historical_data.tail(30),
            use_container_width=True
        )

        fig, ax = plt.subplots(figsize=(12, 5))

        ax.plot(
            historical_data["date"],
            historical_data["cash_inflow"],
            label="Cash Inflow"
        )

        ax.plot(
            historical_data["date"],
            historical_data["cash_outflow"],
            label="Cash Outflow"
        )

        ax.plot(
            historical_data["date"],
            historical_data["net_cashflow"],
            label="Net Cash Flow"
        )

        ax.set_title("Historical Cash Flow")
        ax.set_xlabel("Date")
        ax.set_ylabel("Amount (₹)")
        ax.legend()
        ax.grid(alpha=0.3)

        st.pyplot(fig)
        plt.close(fig)

        # =================================================
        # 13. GENERATE FORECAST
        # =================================================

        if st.button("Generate AI Forecast", type="primary"):

            try:

                model, x_scaler, y_scaler = load_model()

                with st.spinner(
                    "GRU model is generating predictions..."
                ):

                    forecast_df = generate_forecast(
                        historical_data,
                        forecast_days,
                        model,
                        x_scaler,
                        y_scaler
                    )

                st.session_state["forecast_df"] = forecast_df

                st.success("Forecast generated successfully!")

            except Exception as error:
                st.error(f"Forecast generation failed: {error}")

# =====================================================
# 14. FORECAST RESULTS
# =====================================================

if "forecast_df" in st.session_state:

    forecast_df = st.session_state["forecast_df"]

    st.divider()
    st.header("AI Forecast Results")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Inflow",
        f"₹{forecast_df['cash_inflow'].sum():,.2f}"
    )

    col2.metric(
        "Predicted Outflow",
        f"₹{forecast_df['cash_outflow'].sum():,.2f}"
    )

    col3.metric(
        "Predicted Net Cash Flow",
        f"₹{forecast_df['net_cashflow'].sum():,.2f}"
    )

    st.subheader("Forecast Data")

    st.dataframe(
        forecast_df,
        use_container_width=True
    )

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(
        forecast_df["date"],
        forecast_df["cash_inflow"],
        marker="o",
        label="Predicted Inflow"
    )

    ax.plot(
        forecast_df["date"],
        forecast_df["cash_outflow"],
        marker="o",
        label="Predicted Outflow"
    )

    ax.plot(
        forecast_df["date"],
        forecast_df["net_cashflow"],
        marker="o",
        label="Predicted Net Cash Flow"
    )

    ax.set_title("Future Cash Flow Forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("Amount (₹)")
    ax.legend()
    ax.grid(alpha=0.3)

    st.pyplot(fig)
    plt.close(fig)

    csv_data = forecast_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Forecast CSV",
        data=csv_data,
        file_name="cash_flow_forecast.csv",
        mime="text/csv"
    )

# =====================================================
# 15. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Cash Flow Prediction System | "
    "Python | PyTorch | GRU | Streamlit"
)

st.caption(
    "Experimental forecasts trained on synthetic financial data. "
    "Predictions may not generalize to real businesses."
)

# =====================================================
# FASTAPI CONNECTION FUNCTIONS
# =====================================================

def check_api_connection():
    try:
        response = requests.get(
            f"{API_BASE_URL}/health",
            timeout=10
        )

        response.raise_for_status()
        return True

    except requests.RequestException:
        return False


def fetch_transactions():

    try:
        response = requests.get(
            f"{API_BASE_URL}/transactions/",
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"Unable to fetch transactions: {error}")
        return None


def fetch_cashflow_summary():

    try:
        response = requests.get(
            f"{API_BASE_URL}/analytics/summary",
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"Unable to fetch summary: {error}")
        return None


def fetch_daily_analytics():

    try:
        response = requests.get(
            f"{API_BASE_URL}/analytics/daily",
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"Unable to fetch daily analytics: {error}")
        return None


def upload_csv_to_api(uploaded_file):

    try:
        files = {
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "text/csv"
            )
        }

        response = requests.post(
            f"{API_BASE_URL}/transactions/upload",
            files=files,
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"CSV upload failed: {error}")
        return None
if check_api_connection():
    st.sidebar.success("FastAPI Connected")
else:
    st.sidebar.error("FastAPI Disconnected")
uploaded_file = st.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is not None:

    if st.button("Upload CSV to PostgreSQL"):

        result = upload_csv_to_api(uploaded_file)

        if result is not None:
            st.success("CSV uploaded successfully to PostgreSQL!")

            st.json(result)

            st.session_state.pop("api_prediction", None)







  

   

def get_database_cashflow():

    transactions = fetch_transactions()

    if transactions is None:
        return None

    if len(transactions) == 0:
        st.warning("No transactions found in database.")
        return None

    df = pd.DataFrame(transactions)

    # Validate columns
    required_columns = ["date", "type", "amount"]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing transaction columns: {missing}"
        )

    # Convert data types
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.normalize()

    df["amount"] = pd.to_numeric(
        df["amount"],
        errors="coerce"
    )

    df["type"] = (
        df["type"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    if df[["date", "amount"]].isna().any().any():
        raise ValueError("Invalid transaction data.")

    if (df["amount"] < 0).any():
        raise ValueError("Negative transaction amounts found.")

    # Calculate inflow and outflow
    df["cash_inflow"] = np.where(
        df["type"] == "income",
        df["amount"],
        0
    )

    df["cash_outflow"] = np.where(
        df["type"] == "expense",
        df["amount"],
        0
    )

    # Aggregate by date
    daily_df = (
        df.groupby("date", as_index=False)
        .agg(
            cash_inflow=("cash_inflow", "sum"),
            cash_outflow=("cash_outflow", "sum")
        )
    )

    # Calculate net cash flow
    daily_df["net_cashflow"] = (
        daily_df["cash_inflow"] -
        daily_df["cash_outflow"]
    )

    # Ensure correct column order
    daily_df = daily_df[
        [
            "date",
            "cash_inflow",
            "cash_outflow",
            "net_cashflow"
        ]
    ]

    return prepare_daily_data(daily_df)
























# Fetch database data
database_data = get_database_cashflow()

# Display database data
if database_data is not None:

    st.subheader("PostgreSQL Cash Flow Data")

    st.dataframe(
        database_data.tail(10),
        use_container_width=True
    )

else:
    st.warning("No database data available.")

# =====================================================
# GRU PREDICTION API
# =====================================================

def get_next_day_prediction():

    try:
        response = requests.post(
            f"{API_BASE_URL}/predictions/next-day",
            timeout=API_TIMEOUT
        )

        response.raise_for_status()

        return response.json()

    except requests.RequestException as error:
        st.error(f"Prediction API error: {error}")
        return None
# =====================================================
# DISPLAY GRU PREDICTION IN DASHBOARD
# =====================================================

if st.button(
    "Generate Next-Day Prediction",
    type="primary"
):

    prediction = get_next_day_prediction()

    if prediction is not None:
        st.session_state["api_prediction"] = prediction


if "api_prediction" in st.session_state:

    prediction = st.session_state["api_prediction"]

    st.divider()

    st.subheader("GRU Next-Day Forecast")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Predicted Inflow",
        f"₹{prediction['cash_inflow']:,.2f}"
    )

    col2.metric(
        "Predicted Outflow",
        f"₹{prediction['cash_outflow']:,.2f}"
    )

    col3.metric(
        "Net Cash Flow",
        f"₹{prediction['net_cashflow']:,.2f}"
    )
    forecast_date = prediction.get(
        "forecast_date",
        prediction.get("date", "Not available")
    )
   # st.info(
   
   
     #   f"Forecast Date: {prediction['forecast_date']}"
  #  )
display_analytics()
display_forecast()










