

# AI Cash Flow Prediction System

An end-to-end AI-powered cash flow forecasting application built using **PyTorch, FastAPI, PostgreSQL, and Streamlit**. The system stores and analyzes financial transactions and generates next-day, 7-day, and 30-day cash flow forecasts using a GRU deep learning model.

## Project Overview

The AI Cash Flow Prediction System helps users understand historical cash flow and forecast future financial activity.

The application supports:
- Manual financial data entry.
- CSV transaction uploads.
- PostgreSQL-based transaction storage.
- Daily cash flow analytics.
- Next-day cash flow prediction.
- 7-day and 30-day forecasting.
- Interactive visualizations and forecast CSV downloads.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Forecasting Model | GRU |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI |
| Frontend | Streamlit |
| Database | PostgreSQL |
| Model Serialization | Joblib, PyTorch |
| API Communication | REST API |
| Visualization | Streamlit Charts |

## System Architecture

```text
                 User
                  |
                  v
          Streamlit Dashboard
                  |
          REST API Requests
                  |
                  v
              FastAPI
                  |
        +---------+---------+
        |         |         |
        v         v         v
   Transactions Analytics Predictions
        |         |         |
        +---------+---------+
                  |
                  v
              PostgreSQL
                  |
                  v
          Feature Engineering
                  |
                  v
            Data Scaler
                  |
                  v
             GRU Model
                  |
                  v
          Cash Flow Forecast
                  |
                  v
          Streamlit Dashboard
```

## Machine Learning Pipeline

1. Collect historical financial transactions.
2. Aggregate transactions into daily cash inflow and outflow.
3. Perform feature engineering.
4. Generate lag and rolling statistical features.
5. Scale model input features.
6. Pass the latest 30-day sequence to the trained GRU model.
7. Inverse-transform predictions.
8. Generate future cash flow forecasts recursively.

### Model Features

The feature engineering pipeline includes:

- Day, day of week, month, quarter, year.
- Weekend indicator.
- Historical inflow and outflow lags: 1, 7, 14, and 30 days.
- Rolling means and standard deviations: 7, 14, and 30 days.

The model uses 28 input features and predicts cash inflow and cash outflow.

## Project Structure

```text
AI_CashFlow_Prediction/
│
├── api/
│   ├── main.py
│   ├── database.py
│   ├── models/
│   ├── schemas/
│   ├── routes/
│   └── services/
│
├── dashboard/
│   ├── app.py
│   └── components/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
│
├── saved_models/
│   ├── deep_learning/
│   └── preprocessing/
│
├── src/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── preprocessing/
│   ├── training/
│   ├── forecasting/
│   └── evaluation/
│
├── reports/
│   ├── visualizations/
│   ├── model_comparison.csv
│   └── evaluation_results.csv
│
├── tests/
├── config.yaml
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI_CashFlow_Prediction
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure PostgreSQL

Create a PostgreSQL database named:

```sql
CREATE DATABASE cashflow_db;
```

Create a `.env` file in the project root:

```env
DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/cashflow_db
```

Replace `YOUR_PASSWORD` with your PostgreSQL password.

### 5. Start the FastAPI backend

```bash
uvicorn api.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 6. Start the Streamlit dashboard

Open another terminal from the project root:

```bash
streamlit run dashboard/app.py
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health message |
| GET | `/health` | Health check |
| POST | `/transactions/` | Add a transaction |
| GET | `/transactions/` | Retrieve transactions |
| DELETE | `/transactions/{transaction_id}` | Delete a transaction |
| POST | `/transactions/upload` | Upload transaction CSV |
| GET | `/analytics/daily` | Daily cash flow analytics |
| GET | `/analytics/summary` | Cash flow summary |
| POST | `/predictions/next-day` | Next-day prediction |
| POST | `/predictions/future` | 7-day or 30-day forecast |

## Forecasting Capabilities

The application provides:

- **Next-day forecasting:** Predicts the next day's inflow, outflow, and net cash flow.
- **7-day forecasting:** Generates a recursive seven-day forecast.
- **30-day forecasting:** Generates a recursive thirty-day forecast.
- **Forecast visualization:** Displays predicted inflow, outflow, and net cash flow.
- **CSV export:** Allows users to download forecast results.

## Model Evaluation

The GRU model was evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

Evaluation was performed separately for cash inflow, cash outflow, and net cash flow.

Forecasts are experimental and should not be treated as guaranteed financial outcomes.

## Future Improvements

- Deploy the application to a cloud platform.
- Add authentication and user-specific financial accounts.
- Add automated model monitoring.
- Improve forecast reliability with additional historical data.
- Add more interactive financial reports.

## Author

**Ankit Kumar**

AI / Machine Learning | Python | PyTorch | FastAPI | PostgreSQL

