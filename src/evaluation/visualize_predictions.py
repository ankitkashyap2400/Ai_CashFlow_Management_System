
import os
import torch
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader

from src.models.gru import CashFlowGRU
from src.training.train_lstm import CashFlowDataset
from src.training.prepare_lstm_data import prepare_lstm_data

MODEL_PATH = "saved_models/deep_learning/best_gru.pth"
Y_SCALER_PATH = "saved_models/preprocessing/lstm_y_scaler.pkl"
DATA_PATH = "data/processed/features.csv"

OUTPUT_DIR = "reports/visualizations"

SEQUENCE_LENGTH = 30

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

def get_predictions():

    # Prepare data
    (
        X_scaled,
        y_scaled,
        train_indices,
        val_indices,
        test_indices,
        feature_columns
    ) = prepare_lstm_data()

    # Test dataset
    test_dataset = CashFlowDataset(
        X_scaled,
        y_scaled,
        test_indices,
        sequence_length=SEQUENCE_LENGTH
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )

    # Load GRU
    model = load_model(len(feature_columns))

    predictions = []
    actual_values = []

    # Generate predictions
    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            outputs = model(X_batch)

            predictions.extend(outputs.numpy())
            actual_values.extend(y_batch.numpy())

    predictions = np.array(predictions)
    actual_values = np.array(actual_values)

    # Inverse scaling
    y_scaler = joblib.load(Y_SCALER_PATH)

    predictions = y_scaler.inverse_transform(
        predictions
    )

    actual_values = y_scaler.inverse_transform(
        actual_values
    )

    # Calculate net cash flow
    predicted_net = (
        predictions[:, 0] - predictions[:, 1]
    )

    actual_net = (
        actual_values[:, 0] - actual_values[:, 1]
    )

    return (
        predictions,
        actual_values,
        predicted_net,
        actual_net,
        test_indices
    )

def plot_comparison(
    dates,
    actual,
    predicted,
    title,
    filename
):

    plt.figure(figsize=(12, 6))

    plt.plot(
        dates,
        actual,
        label="Actual",
        linewidth=2
    )

    plt.plot(
        dates,
        predicted,
        label="Predicted",
        linewidth=2
    )

    plt.title(title)

    plt.xlabel("Date")
    plt.ylabel("Amount (₹)")

    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.xticks(rotation=45)

    plt.tight_layout()

    output_path = os.path.join(
        OUTPUT_DIR,
        filename
    )

    plt.savefig(
        output_path,
        dpi=300
    )

    plt.close()

    print("Saved:", output_path)

def main():

    os.makedirs(
        OUTPUT_DIR,
        exist_ok=True
    )

    (
        predictions,
        actual_values,
        predicted_net,
        actual_net,
        test_indices
    ) = get_predictions()

    # Load dates
    df = pd.read_csv(DATA_PATH)

    df["date"] = pd.to_datetime(df["date"])

    dates = df.iloc[test_indices]["date"]

    # Cash inflow chart
    plot_comparison(
        dates,
        actual_values[:, 0],
        predictions[:, 0],
        "GRU - Actual vs Predicted Cash Inflow",
        "cash_inflow_comparison.png"
    )

    # Cash outflow chart
    plot_comparison(
        dates,
        actual_values[:, 1],
        predictions[:, 1],
        "GRU - Actual vs Predicted Cash Outflow",
        "cash_outflow_comparison.png"
    )

    # Net cash flow chart
    plot_comparison(
        dates,
        actual_net,
        predicted_net,
        "GRU - Actual vs Predicted Net Cash Flow",
        "net_cashflow_comparison.png"
    )

    print("\nAll visualization charts generated successfully!")

if __name__ == "__main__":
   
   
   
   
    main()