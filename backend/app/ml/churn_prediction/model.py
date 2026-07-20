"""
Churn prediction model definition.

Identical architecture pattern to `EscalationMLP` — a custom PyTorch
feedforward network over structured customer relationship features,
ending in a single logit for binary classification via
`BCEWithLogitsLoss`.
"""

import torch
import torch.nn as nn


class ChurnMLP(nn.Module):
    """Feedforward binary classifier predicting customer churn probability."""

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.3) -> None:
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
        """Returns raw logits of shape (batch_size,) — squeeze before loss/sigmoid."""
        return self.network(x).squeeze(-1)


def build_model(input_dim: int, hidden_dims: list[int], dropout: float = 0.3) -> ChurnMLP:
    """Construct a `ChurnMLP` with the given architecture."""
    return ChurnMLP(input_dim=input_dim, hidden_dims=hidden_dims, dropout=dropout)
