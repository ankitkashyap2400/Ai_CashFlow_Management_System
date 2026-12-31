
import torch
from torch.utils.data import Dataset


class CashFlowDataset(Dataset):

    def __init__(self, X, y, sequence_length=30):

        self.X = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.y = torch.tensor(
            y,
            dtype=torch.float32
        )

        self.sequence_length = sequence_length

    def __len__(self):

        return len(self.X) - self.sequence_length

    def __getitem__(self, index):

        X_sequence = self.X[
            index:index + self.sequence_length
        ]

        y_target = self.y[
            index + self.sequence_length
        ]

        return X_sequence, y_target
