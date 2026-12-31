
import torch
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from src.models.gru import CashFlowGRU
from src.preprocessing.feature_engineering import create_features


BASE_DIR = Path(__file__).resolve().parents[2]


class PredictionService:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        model_path = (
            BASE_DIR / "saved_models" / "deep_learning" / "best_gru.pth"
        )

        X_scaler_path = (
            BASE_DIR / "saved_models" / "preprocessing" / "lstm_X_scaler.pkl"
        )

        y_scaler_path = (
            BASE_DIR / "saved_models" / "preprocessing" / "lstm_y_scaler.pkl"
        )

        for path in [
            model_path,
            X_scaler_path,
            y_scaler_path
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required file not found: {path}"
                )

        self.X_scaler = joblib.load(X_scaler_path)
        self.y_scaler = joblib.load(y_scaler_path)

        input_size = self.X_scaler.n_features_in_

        if input_size != 28:
            raise ValueError(
                f"Expected 28 input features, got {input_size}"
            )

        self.model = CashFlowGRU(
            input_size=input_size,
            hidden_size=64,
            num_layers=2,
            output_size=2,
            dropout=0.2
        ).to(self.device)

        state_dict = torch.load(
            model_path,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(state_dict)
        self.model.eval()

        print("GRU model loaded successfully!")
        print(f"Device: {self.device}")
        print(f"Input features: {input_size}")

    # NEXT-DAY PREDICTION

    def predict_next_day(self, sequence):

        sequence = np.asarray(
            sequence,
            dtype=np.float32
        )

        if sequence.shape != (30, 28):
            raise ValueError(
                f"Expected input shape (30, 28), got {sequence.shape}"
            )

        scaled_sequence = self.X_scaler.transform(
            sequence
        )

        input_tensor = torch.tensor(
            scaled_sequence,
            dtype=torch.float32
        ).unsqueeze(0).to(self.device)

        with torch.no_grad():
            prediction = self.model(input_tensor)

        prediction = prediction.cpu().numpy()

        prediction = self.y_scaler.inverse_transform(
            prediction
        )

        cash_inflow = max(
            0.0, float(prediction[0][0])
        )

        cash_outflow = max(
            0.0, float(prediction[0][1])
        )

        net_cashflow = cash_inflow - cash_outflow

        return {
            "cash_inflow": round(cash_inflow, 2),
            "cash_outflow": round(cash_outflow, 2),
            "net_cashflow": round(net_cashflow, 2)
        }

    # FUTURE FORECASTING

    def predict_future(self, history_df, forecast_days=7):

        if forecast_days not in [7, 30]:
            raise ValueError(
                "Forecast days must be 7 or 30."
            )

        history = history_df.copy()

        history["date"] = pd.to_datetime(
            history["date"]
        )

        history = history.sort_values(
            "date"
        ).reset_index(drop=True)

        required_columns = [
            "date",
            "cash_inflow",
            "cash_outflow"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in history.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing history columns: {missing_columns}"
            )

        if len(history) < 60:
            raise ValueError(
                "At least 60 days of historical data are required."
            )

        predictions = []

        for day in range(forecast_days):

            feature_df = create_features(history)

            feature_columns = [
                col for col in feature_df.columns
                if col not in [
                    "date",
                    "net_cashflow"
                ]
            ]

            if len(feature_columns) != 28:
                raise ValueError(
                    f"Expected 28 features, got {len(feature_columns)}."
                )

            latest_sequence = feature_df[
                feature_columns
            ].tail(30).to_numpy(
                dtype=np.float32
            )

            if latest_sequence.shape != (30, 28):
                raise ValueError(
                    f"Invalid sequence shape: {latest_sequence.shape}"
                )

            prediction = self.predict_next_day(
                latest_sequence
            )

            next_date = (
                history["date"].max()
                + pd.Timedelta(days=1)
            )

            cash_inflow = prediction["cash_inflow"]
            cash_outflow = prediction["cash_outflow"]

            net_cashflow = cash_inflow - cash_outflow

            predictions.append({
                "date": next_date.strftime("%Y-%m-%d"),
                "cash_inflow": cash_inflow,
                "cash_outflow": cash_outflow,
                "net_cashflow": round(net_cashflow, 2)
            })

            new_row = pd.DataFrame([{
                "date": next_date,
                "cash_inflow": cash_inflow,
                "cash_outflow": cash_outflow,
                "net_cashflow": net_cashflow
            }])

            history = pd.concat(
                [history, new_row],
                ignore_index=True
            )

        return predictions


# CREATE SERVICE INSTANCE

prediction_service = PredictionService()
