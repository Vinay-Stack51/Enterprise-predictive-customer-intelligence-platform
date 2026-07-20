"""
Resolution time prediction model definition.

A custom PyTorch feedforward regressor over structured call/agent
features. Ends in a single continuous output (no activation), trained
with `MSELoss` against the standardized target.
"""

import torch
import torch.nn as nn


class ResolutionTimeMLP(nn.Module):
    """Feedforward regressor predicting standardized call resolution time."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw continuous predictions of shape (batch_size,)."""
        return self.network(x).squeeze(-1)


def build_model(input_dim: int, hidden_dims: list[int], dropout: float = 0.2) -> ResolutionTimeMLP:
    """Construct a `ResolutionTimeMLP` with the given architecture."""
    return ResolutionTimeMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
