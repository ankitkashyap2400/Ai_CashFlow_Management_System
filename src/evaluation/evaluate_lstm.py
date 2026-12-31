
import torch
import numpy as np
import pandas as pd
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.lstm import CashFlowLSTM
from src.training.prepare_lstm_data import prepare_lstm_data
from src.training.train_lstm import CashFlowDataset
from torch.utils.data import DataLoader

def evaluate_lstm():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    (
        X,
        y,
        train_indices,
        val_indices,
        test_indices,
        feature_columns
    ) = prepare_lstm_data()

    test_dataset = CashFlowDataset(
        X, y, test_indices
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False
    )

    model = CashFlowLSTM(
        input_size=X.shape[1],
        hidden_size=64,
        num_layers=2,
        output_size=2
    ).to(device)

    model.load_state_dict(
        torch.load(
            "saved_models/deep_learning/best_lstm.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    predictions = []
    actuals = []

    with torch.no_grad():

        for batch_X, batch_y in test_loader:

            batch_X = batch_X.to(device)

            output = model(batch_X)

            predictions.extend(
                output.cpu().numpy()
            )

            actuals.extend(
                batch_y.numpy()
            )

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    # Inverse transformation
    scaler = joblib.load(
        "saved_models/preprocessing/lstm_y_scaler.pkl"
    )

    predictions = scaler.inverse_transform(predictions)
    actuals = scaler.inverse_transform(actuals)

    targets = [
        "cash_inflow",
        "cash_outflow"
    ]

    print("\nLSTM Test Results")

    for i, target in enumerate(targets):

        mae = mean_absolute_error(
            actuals[:, i],
            predictions[:, i]
        )

        rmse = np.sqrt(
            mean_squared_error(
                actuals[:, i],
                predictions[:, i]
            )
        )

        r2 = r2_score(
            actuals[:, i],
            predictions[:, i]
        )

        print(f"\n{target}")
        print(f"MAE: {mae:.2f}")
        print(f"RMSE: {rmse:.2f}")
        print(f"R2: {r2:.4f}")

    # Derive net cash flow
    actual_net = actuals[:, 0] - actuals[:, 1]
    predicted_net = predictions[:, 0] - predictions[:, 1]

    print("\nnet_cashflow")
    print(
        "MAE:",
        mean_absolute_error(actual_net, predicted_net)
    )

    print(
        "RMSE:",
        np.sqrt(mean_squared_error(actual_net, predicted_net))
    )

    print(
        "R2:",
        r2_score(actual_net, predicted_net)
    )

if __name__ == "__main__":
    evaluate_lstm()