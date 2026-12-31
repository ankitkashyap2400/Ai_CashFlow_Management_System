
import torch
import torch.nn as nn


class CashFlowGRU(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size=64,
        num_layers=2,
        output_size=2,
        dropout=0.2
    ):

        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc = nn.Linear(
            hidden_size,
            output_size
        )

    
    
    
    
    def forward(self, x):

        output, hidden = self.gru(x)

        last_output = output[:, -1, :]

        predictions = self.fc(last_output)

        return predictions
