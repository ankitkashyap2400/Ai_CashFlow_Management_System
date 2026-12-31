
import torch
import torch.nn as nn
import numpy as np
import os

from torch.utils.data import Dataset, DataLoader

from src.models.lstm import CashFlowLSTM
from src.training.prepare_lstm_data import prepare_lstm_data

class CashFlowDataset(Dataset):

    def __init__(self, X, y, indices, sequence_length=30):

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

        self.indices = indices
        self.sequence_length = sequence_length

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):

        target_index = self.indices[index]

        X_sequence = self.X[
            target_index - self.sequence_length:target_index
        ]

        y_target = self.y[target_index]

        return X_sequence, y_target

def train_lstm():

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

    train_dataset = CashFlowDataset(
        X, y, train_indices
    )

    val_dataset = CashFlowDataset(
        X, y, val_indices
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False
    )

    model = CashFlowLSTM(
        input_size=X.shape[1],
        hidden_size=64,
        num_layers=2,
        output_size=2
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    best_val_loss = float("inf")

    epochs = 50

    for epoch in range(epochs):

        model.train()

        train_loss = 0

        for batch_X, batch_y in train_loader:

            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()

            outputs = model(batch_X)

            loss = criterion(outputs, batch_y)

            loss.backward()

            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()

        val_loss = 0

        with torch.no_grad():

            for batch_X, batch_y in val_loader:

                batch_X = batch_X.to(device)
                batch_y = batch_y.to(device)

                outputs = model(batch_X)

                loss = criterion(outputs, batch_y)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch+1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Val Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            os.makedirs(
                "saved_models/deep_learning",
                exist_ok=True
            )

            torch.save(
                model.state_dict(),
                "saved_models/deep_learning/best_lstm.pth"
            )

            print("Best model saved!")

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)

if __name__ == "__main__":
    train_lstm()