
import torch
import torch.nn as nn
import os

from torch.utils.data import DataLoader

from src.models.gru import CashFlowGRU
from src.training.train_lstm import CashFlowDataset
from src.training.prepare_lstm_data import prepare_lstm_data


def train_gru():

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

    model = CashFlowGRU(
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
                "saved_models/deep_learning/best_gru.pth"
            )

            print("Best GRU model saved!")

    print("\nGRU training completed!")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    train_gru()
