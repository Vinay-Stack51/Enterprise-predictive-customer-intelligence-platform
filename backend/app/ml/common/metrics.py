"""
Shared evaluation metric helpers used by every model's `evaluate.py`.

Centralizing these ensures every classifier reports the same metric set
(accuracy, precision, recall, F1, confusion matrix) and every regressor
reports the same set (MAE, RMSE, R2), so evaluation reports are
consistent across all nine predictive models.
"""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, average: str = "weighted"
) -> dict[str, Any]:
    """Compute standard classification metrics for a set of predictions."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average=average, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average=average, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, average=average, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    """Compute standard regression metrics for a set of predictions."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mse)),
        "r2_score": float(r2_score(y_true, y_pred)),
    }
