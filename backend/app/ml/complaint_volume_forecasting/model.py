"""
Complaint volume forecasting model definition.

A custom PyTorch LSTM sequence model: processes a `lookback_window`-day
sequence of `(scaled_complaint_count, sin(day_of_week), cos(day_of_week))`
and predicts the next day's scaled complaint count from the final
hidden state via a linear head.
"""

import torch
import torch.nn as nn


class ComplaintVolumeLSTM(nn.Module):
    """LSTM-based forecaster predicting next-day complaint volume from a day-window sequence."""

    def __init__(
        self, input_size: int, hidden_size: int, num_layers: int, dropout: float = 0.2
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor of shape (batch_size, lookback_window, input_size).

        Returns:
            tensor of shape (batch_size,) — predicted next-day scaled complaint count.
        """
        lstm_out, (hidden, _) = self.lstm(x)
        final_hidden = hidden[-1]  # (batch_size, hidden_size) from the last LSTM layer
        return self.head(final_hidden).squeeze(-1)


def build_model(
    input_size: int, hidden_size: int, num_layers: int, dropout: float = 0.2
) -> ComplaintVolumeLSTM:
    """Construct a `ComplaintVolumeLSTM` with the given architecture."""
    return ComplaintVolumeLSTM(
        input_size=input_size, hidden_size=hidden_size, num_layers=num_layers, dropout=dropout
    )
