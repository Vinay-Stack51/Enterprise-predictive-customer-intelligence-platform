"""
PyTorch Dataset for the satisfaction prediction model.

Identical structure to `ResolutionTimeDataset` — wraps precomputed
feature/target numpy arrays as tensors for regression training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class SatisfactionDataset(Dataset):
    """Wraps featurized (X, y) numpy arrays for the satisfaction regression MLP."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"features": self.features[idx], "target": self.targets[idx]}
