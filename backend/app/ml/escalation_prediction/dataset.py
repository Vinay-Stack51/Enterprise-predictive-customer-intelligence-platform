"""
PyTorch Dataset for the escalation prediction model.

Wraps precomputed feature/label numpy arrays (produced by
`preprocess.py`) as tensors for training/evaluation.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class EscalationDataset(Dataset):
    """Wraps featurized (X, y) numpy arrays for the escalation prediction MLP."""

    def __init__(self, features: np.ndarray, labels: np.ndarray) -> None:
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"features": self.features[idx], "label": self.labels[idx]}
