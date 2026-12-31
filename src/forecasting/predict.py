
import torch
import pandas as pd
import joblib
import numpy as np

from src.models.gru import CashFlowGRU


# File paths
DATA_PATH = "data/processed/features.csv"

MODEL_PATH = "saved_models/deep_learning/best_gru.pth"

X_SCALER_PATH = "saved_models/preprocessing/lstm_X_scaler.pkl"

Y_SCALER_PATH = "saved_models/preprocessing/lstm_y_scaler.pkl"

SEQUENCE_LENGTH = 30


def main():

    # 1. Load dataset
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    df = df.sort_values("date").reset_index(drop=True)

    # 2. Select the same features used during training
    feature_columns = [
        col for col in df.columns
        if col not in ["date", "net_cashflow"]
    ]

    X = df[feature_columns].values

    # 3. Load scalers
    X_scaler = joblib.load(X_SCALER_PATH)
    y_scaler = joblib.load(Y_SCALER_PATH)

    # 4. Take latest 30 days
    latest_sequence = X[-SEQUENCE_LENGTH:]

    if len(latest_sequence) != SEQUENCE_LENGTH:
        raise ValueError("Not enough historical data for forecasting.")

    # 5. Scale input
    latest_sequence_scaled = X_scaler.transform(latest_sequence)

    # Convert to PyTorch tensor
    input_tensor = torch.tensor(
        latest_sequence_scaled,
        dtype=torch.float32
    ).unsqueeze(0)

    # Shape: [1, 30, 28]
    print("Input shape:", input_tensor.shape)

    # 6. Load GRU model
    model = CashFlowGRU(
        input_size=len(feature_columns),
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

    # 7. Generate prediction
    with torch.no_grad():
        prediction_scaled = model(input_tensor).numpy()

    # 8. Convert predictions back to original scale
    prediction = y_scaler.inverse_transform(prediction_scaled)

    predicted_inflow = float(prediction[0, 0])
    predicted_outflow = float(prediction[0, 1])

    predicted_net_cashflow = (
        predicted_inflow - predicted_outflow
    )

    # 9. Forecast date
    latest_date = df["date"].max()
    forecast_date = latest_date + pd.Timedelta(days=1)

    # 10. Display results
    print("\nNEXT DAY CASH FLOW FORECAST")
    print("=" * 40)

    print("Forecast date:", forecast_date.date())

    print(f"Predicted inflow: ₹{predicted_inflow:,.2f}")

    print(f"Predicted outflow: ₹{predicted_outflow:,.2f}")

    print(f"Predicted net cash flow: ₹{predicted_net_cashflow:,.2f}")


if __name__ == "__main__":
    main()
