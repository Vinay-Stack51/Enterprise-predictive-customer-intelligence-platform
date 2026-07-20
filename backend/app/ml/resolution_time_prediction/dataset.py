"""
PyTorch Dataset for the resolution time prediction model.

Wraps precomputed feature/target numpy arrays (produced by
`preprocess.py`) as tensors for regression training/evaluation.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class ResolutionTimeDataset(Dataset):
    """Wraps featurized (X, y) numpy arrays for the resolution time regression MLP."""

    def __init__(self, features: np.ndarray, targets: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"features": self.features[idx], "target": self.targets[idx]}
