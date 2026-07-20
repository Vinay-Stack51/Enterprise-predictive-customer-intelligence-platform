"""
Severity prediction model definition.

A custom PyTorch feedforward network (MLP) over structured
complaint/call features, ending in `num_labels` raw logits for
multi-class classification via `CrossEntropyLoss`.
"""

import torch
import torch.nn as nn


class SeverityMLP(nn.Module):
    """Feedforward multi-class classifier predicting issue severity level."""

    def __init__(self, input_dim: int, num_labels: int, hidden_dims: list[int], dropout: float = 0.3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_labels))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns raw logits of shape (batch_size, num_labels)."""
        return self.network(x)


def build_model(input_dim: int, num_labels: int, hidden_dims: list[int], dropout: float = 0.3) -> SeverityMLP:
    """Construct a `SeverityMLP` with the given architecture."""
    return SeverityMLP(input_dim=input_dim, num_labels=num_labels, hidden_dims=hidden_dims, dropout=dropout)
