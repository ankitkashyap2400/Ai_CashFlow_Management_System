
import os
import torch
import numpy as np
import pandas as pd
import joblib

from torch.utils.data import DataLoader
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from src.models.gru import CashFlowGRU
from src.training.prepare_lstm_data import prepare_lstm_data
from src.training.train_lstm import CashFlowDataset


# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "saved_models/deep_learning/best_gru.pth"

X_SCALER_PATH = (
    "saved_models/preprocessing/lstm_X_scaler.pkl"
)

Y_SCALER_PATH = (
    "saved_models/preprocessing/lstm_y_scaler.pkl"
)

OUTPUT_PATH = "reports/gru_test_predictions.csv"

BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# 2. PREPARE TEST DATA
# ==========================================

print("\nPreparing test dataset...")

X, y, train_indices, val_indices, test_indices, feature_columns = (
    prepare_lstm_data()
)

print("Input shape:", X.shape)
print("Target shape:", y.shape)
print("Features:", len(feature_columns))

test_dataset = CashFlowDataset(
    X,
    y,
    test_indices
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Test samples:", len(test_dataset))


# ==========================================
# 3. LOAD TRAINED GRU MODEL
# ==========================================

print("\nLoading GRU model...")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(MODEL_PATH)

model = CashFlowGRU(
    input_size=X.shape[1],
    hidden_size=64,
    num_layers=2,
    output_size=2,
    dropout=0.2
).to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)

model.eval()

print("GRU model loaded successfully!")
print("Device:", DEVICE)


# ==========================================
# 4. GENERATE PREDICTIONS
# ==========================================

print("\nGenerating predictions...")

actual_scaled = []
predicted_scaled = []

with torch.no_grad():

    for inputs, targets in test_loader:

        inputs = inputs.to(DEVICE)

        outputs = model(inputs)

        actual_scaled.extend(targets.numpy())
        predicted_scaled.extend(outputs.cpu().numpy())


actual_scaled = np.asarray(actual_scaled)
predicted_scaled = np.asarray(predicted_scaled)

if len(actual_scaled) == 0:
    raise ValueError("No test predictions generated.")

print("Actual shape:", actual_scaled.shape)
print("Predicted shape:", predicted_scaled.shape)


# ==========================================
# 5. LOAD SCALERS AND INVERSE TRANSFORM
# ==========================================

print("\nLoading scalers...")

if not os.path.exists(Y_SCALER_PATH):
    raise FileNotFoundError(Y_SCALER_PATH)

y_scaler = joblib.load(Y_SCALER_PATH)

actual = y_scaler.inverse_transform(actual_scaled)
predicted = y_scaler.inverse_transform(predicted_scaled)


# ==========================================
# 6. EVALUATE INFLOW AND OUTFLOW
# ==========================================

print("\nGRU MODEL EVALUATION")
print("=" * 55)

target_names = ["Cash Inflow", "Cash Outflow"]

for i, name in enumerate(target_names):

    mae = mean_absolute_error(
        actual[:, i],
        predicted[:, i]
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual[:, i],
            predicted[:, i]
        )
    )

    r2 = r2_score(
        actual[:, i],
        predicted[:, i]
    )

    print(f"\n{name}")
    print("-" * 40)
    print(f"MAE:      ₹{mae:.2f}")
    print(f"RMSE:     ₹{rmse:.2f}")
    print(f"R2 Score: {r2:.4f}")


# ==========================================
# 7. NET CASH FLOW EVALUATION
# ==========================================

actual_net = actual[:, 0] - actual[:, 1]
predicted_net = predicted[:, 0] - predicted[:, 1]

print("\nNET CASH FLOW EVALUATION")
print("=" * 55)

print(
    "MAE:",
    mean_absolute_error(actual_net, predicted_net)
)

print(
    "RMSE:",
    np.sqrt(mean_squared_error(actual_net, predicted_net))
)

print(
    "R2 Score:",
    r2_score(actual_net, predicted_net)
)


# ==========================================
# 8. ACTUAL VS PREDICTED
# ==========================================

print("\nACTUAL VS PREDICTED")
print("=" * 65)

for i in range(min(10, len(actual))):

    print(f"\nSample {i + 1}")

    print(f"Actual Inflow: ₹{actual[i, 0]:.2f}")
    print(f"Predicted Inflow: ₹{predicted[i, 0]:.2f}")

    print(f"Actual Outflow: ₹{actual[i, 1]:.2f}")
    print(f"Predicted Outflow: ₹{predicted[i, 1]:.2f}")


# ==========================================
# 9. SAVE RESULTS
# ==========================================

os.makedirs("reports", exist_ok=True)

results = pd.DataFrame({
    "actual_inflow": actual[:, 0],
    "predicted_inflow": predicted[:, 0],
    "actual_outflow": actual[:, 1],
    "predicted_outflow": predicted[:, 1],
    "actual_net_cashflow": actual_net,
    "predicted_net_cashflow": predicted_net
})

results.to_csv(OUTPUT_PATH, index=False)

print("\nGRU evaluation completed!")
print("Results saved to:", OUTPUT_PATH)
