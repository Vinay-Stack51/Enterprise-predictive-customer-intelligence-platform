"""
PyTorch Dataset for the complaint volume forecasting model.

Wraps precomputed sliding-window sequences (shape
`[num_windows, lookback_window, num_features]`) and their next-day
targets as tensors for LSTM training.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class ComplaintVolumeDataset(Dataset):
    """Wraps windowed (X, y) numpy arrays for the complaint volume LSTM."""

    def __init__(self, sequences: np.ndarray, targets: np.ndarray) -> None:
        self.sequences = torch.tensor(sequences, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.float32)

    def __len__(self) -> int:
        return self.sequences.shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {"sequence": self.sequences[idx], "target": self.targets[idx]}
