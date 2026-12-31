
import os
import torch
import pandas as pd
import joblib

from src.models.gru import CashFlowGRU
from src.preprocessing.feature_engineering import create_features


# File paths
DATA_PATH = "data/processed/daily_cashflow.csv"

MODEL_PATH = "saved_models/deep_learning/best_gru.pth"

X_SCALER_PATH = "saved_models/preprocessing/lstm_X_scaler.pkl"

Y_SCALER_PATH = "saved_models/preprocessing/lstm_y_scaler.pkl"

OUTPUT_PATH = "reports/forecast_30_days.csv"

SEQUENCE_LENGTH = 30
FORECAST_DAYS = 30


def load_model(input_size):

    model = CashFlowGRU(
        input_size=input_size,
        hidden_size=64,
        num_layers=2,
        output_size=2,
        dropout=0.2
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(checkpoint)
    model.eval()

    return model


def predict_next_day(
    model,
    history,
    feature_columns,
    X_scaler,
    y_scaler
):

    # Generate features using original feature logic
    feature_df = create_features(history)

    # Keep the original training feature order
    X = feature_df[feature_columns].values

    # Latest 30 observations
    sequence = X[-SEQUENCE_LENGTH:]

    if len(sequence) != SEQUENCE_LENGTH:
        raise ValueError("Insufficient historical data.")

    # Scale features
    sequence_scaled = X_scaler.transform(sequence)

    input_tensor = torch.tensor(
        sequence_scaled,
        dtype=torch.float32
    ).unsqueeze(0)

    # Model prediction
    with torch.no_grad():

        prediction_scaled = model(input_tensor).numpy()

    # Convert back to original values
    prediction = y_scaler.inverse_transform(
        prediction_scaled
    )

    predicted_inflow = float(prediction[0, 0])

    predicted_outflow = float(prediction[0, 1])

    return predicted_inflow, predicted_outflow


def main():

    # Load historical data
    history = pd.read_csv(DATA_PATH)

    history["date"] = pd.to_datetime(history["date"])

    history = history.sort_values(
        "date"
    ).reset_index(drop=True)

    # Recover feature columns
    initial_features = create_features(history)

    feature_columns = [
        col for col in initial_features.columns
        if col not in ["date", "net_cashflow"]
    ]

    print("Input features:", len(feature_columns))

    # Load scalers
    X_scaler = joblib.load(X_SCALER_PATH)

    y_scaler = joblib.load(Y_SCALER_PATH)

    # Load existing GRU model
    model = load_model(len(feature_columns))

    forecast_results = []

    # Recursive forecasting
    for day in range(FORECAST_DAYS):

        predicted_inflow, predicted_outflow = predict_next_day(
            model,
            history,
            feature_columns,
            X_scaler,
            y_scaler
        )

        forecast_date = (
            history["date"].max()
            + pd.Timedelta(days=1)
        )

        predicted_net = (
            predicted_inflow - predicted_outflow
        )

        forecast_results.append({
            "date": forecast_date,
            "predicted_inflow": predicted_inflow,
            "predicted_outflow": predicted_outflow,
            "predicted_net_cashflow": predicted_net
        })

        # Add predictions to history
        new_row = pd.DataFrame([{
            "date": forecast_date,
            "cash_inflow": predicted_inflow,
            "cash_outflow": predicted_outflow,
            "net_cashflow": predicted_net
        }])

        history = pd.concat(
            [history, new_row],
            ignore_index=True
        )

        print(
            f"Day {day + 1}: {forecast_date.date()} | "
            f"Inflow: ₹{predicted_inflow:,.2f} | "
            f"Outflow: ₹{predicted_outflow:,.2f} | "
            f"Net: ₹{predicted_net:,.2f}"
        )

    # Save forecast
    forecast_df = pd.DataFrame(forecast_results)

    os.makedirs("reports", exist_ok=True)

    forecast_df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print("\n30-DAY CASH FLOW FORECAST")
    print("=" * 60)

    print(forecast_df.to_string(index=False))

    print("\nTOTAL FORECAST")

    print(
        f"Total inflow: ₹"
        f"{forecast_df['predicted_inflow'].sum():,.2f}"
    )

    print(
        f"Total outflow: ₹"
        f"{forecast_df['predicted_outflow'].sum():,.2f}"
    )

    print(
        f"Total net cash flow: ₹"
        f"{forecast_df['predicted_net_cashflow'].sum():,.2f}"
    )

    print("\nForecast saved successfully!")
    print("Location:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
