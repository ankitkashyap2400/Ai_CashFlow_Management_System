
import os
import torch
import pandas as pd
import numpy as np
import joblib

from torch.utils.data import DataLoader
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.gru import CashFlowGRU
from src.training.train_lstm import CashFlowDataset
from src.training.prepare_lstm_data import prepare_lstm_data


MODEL_PATH = "saved_models/deep_learning/best_gru.pth"
Y_SCALER_PATH = "saved_models/preprocessing/lstm_y_scaler.pkl"
DATA_PATH = "data/processed/features.csv"

OUTPUT_DIR = "reports/error_analysis"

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


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    bias = np.mean(predicted - actual)

    # MAPE: exclude zero actual values
    nonzero_mask = actual != 0

    if nonzero_mask.any():

        mape = np.mean(
            np.abs(
                (actual[nonzero_mask] - predicted[nonzero_mask])
                / actual[nonzero_mask]
            )
        ) * 100

    else:
        mape = np.nan

    return mae, rmse, r2, bias, mape


def get_predictions():

    (
        X_scaled,
        y_scaled,
        train_indices,
        val_indices,
        test_indices,
        feature_columns
    ) = prepare_lstm_data()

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

    model = load_model(len(feature_columns))

    predictions = []
    actual_values = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            outputs = model(X_batch)

            predictions.extend(outputs.numpy())
            actual_values.extend(y_batch.numpy())

    predictions = np.array(predictions)
    actual_values = np.array(actual_values)

    # Inverse scaling
    y_scaler = joblib.load(Y_SCALER_PATH)

    predictions = y_scaler.inverse_transform(predictions)
    actual_values = y_scaler.inverse_transform(actual_values)

    return predictions, actual_values, test_indices


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    predictions, actual_values, test_indices = get_predictions()

    actual_inflow = actual_values[:, 0]
    actual_outflow = actual_values[:, 1]

    predicted_inflow = predictions[:, 0]
    predicted_outflow = predictions[:, 1]

    actual_net = actual_inflow - actual_outflow
    predicted_net = predicted_inflow - predicted_outflow

    # Load dates
    df = pd.read_csv(DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    dates = df.iloc[test_indices]["date"].reset_index(drop=True)

    targets = {
        "cash_inflow": (actual_inflow, predicted_inflow),
        "cash_outflow": (actual_outflow, predicted_outflow),
        "net_cashflow": (actual_net, predicted_net)
    }

    metrics_results = []

    print("\nGRU ERROR ANALYSIS")
    print("=" * 65)

    for target, (actual, predicted) in targets.items():

        mae, rmse, r2, bias, mape = calculate_metrics(
            actual,
            predicted
        )

        metrics_results.append({
            "target": target,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Bias": bias,
            "MAPE_percent": mape
        })

        print(f"\n{target.upper()}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")
        print(f"Bias: {bias:.2f}")
        print(f"MAPE: {mape:.2f}%")

    # Save metrics
    metrics_df = pd.DataFrame(metrics_results)

    metrics_df.to_csv(
        os.path.join(OUTPUT_DIR, "metrics.csv"),
        index=False
    )

    # Save detailed predictions
    results_df = pd.DataFrame({
        "date": dates,

        "actual_inflow": actual_inflow,
        "predicted_inflow": predicted_inflow,
        "inflow_error": predicted_inflow - actual_inflow,

        "actual_outflow": actual_outflow,
        "predicted_outflow": predicted_outflow,
        "outflow_error": predicted_outflow - actual_outflow,

        "actual_net_cashflow": actual_net,
        "predicted_net_cashflow": predicted_net,
        "net_cashflow_error": predicted_net - actual_net
    })

    results_df["absolute_net_error"] = (
        results_df["net_cashflow_error"].abs()
    )

    results_df.to_csv(
        os.path.join(OUTPUT_DIR, "detailed_predictions.csv"),
        index=False
    )

    # Find largest errors
    worst_days = results_df.nlargest(
        10,
        "absolute_net_error"
    )

    worst_days.to_csv(
        os.path.join(OUTPUT_DIR, "worst_prediction_days.csv"),
        index=False
    )

    print("\nTOP 10 LARGEST NET CASH FLOW ERRORS")
    print("=" * 65)

    print(
        worst_days[
            [
                "date",
                "actual_net_cashflow",
                "predicted_net_cashflow",
                "absolute_net_error"
            ]
        ].to_string(index=False)
    )

    print("\nError analysis completed successfully!")
    print("Reports saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
