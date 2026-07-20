"""
Evaluation script for the resolution time prediction model.

Loads the best checkpoint, runs it against the held-out test split,
inverse-transforms predictions back to raw minutes using the persisted
target scaler, and computes regression metrics (MAE/RMSE/R2) on the
interpretable minutes scale.

Usage:
    python -m app.ml.resolution_time_prediction.evaluate
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import regression_metrics
from app.ml.resolution_time_prediction.dataset import ResolutionTimeDataset
from app.ml.resolution_time_prediction.model import build_model
from app.ml.resolution_time_prediction.train import load_config

logger = get_logger(__name__)


def evaluate() -> dict:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device("cpu")

    store = ArtifactStore(config["model_name"])
    metadata = store.load_metadata()
    target_scaler = store.load_object(store.target_scaler_path)

    test_data = np.load(processed_dir / "test.npz")
    y_raw = test_data["y_raw"]
    test_dataset = ResolutionTimeDataset(test_data["X"], test_data["y"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(
        metadata["input_dim"], metadata.get("hidden_dims", config["hidden_dims"]), metadata.get("dropout", config["dropout"])
    ).to(device)
    model.load_state_dict(store.load_torch_state(map_location="cpu"))
    model.eval()

    all_preds_scaled = []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            preds = model(features)
            all_preds_scaled.extend(preds.cpu().numpy().tolist())

    preds_scaled = np.array(all_preds_scaled).reshape(-1, 1)
    preds_minutes = target_scaler.inverse_transform(preds_scaled).ravel()
    preds_minutes = np.clip(preds_minutes, a_min=0.0, a_max=None)

    metrics = regression_metrics(y_raw, preds_minutes)
    store.save_metrics(metrics)
    logger.info(
        "Evaluation complete",
        extra={"test_mae_minutes": metrics["mae"], "test_rmse_minutes": metrics["rmse"], "test_r2": metrics["r2_score"]},
    )
    return metrics


if __name__ == "__main__":
    results = evaluate()
    print(f"Test MAE: {results['mae']:.2f} minutes")
    print(f"Test RMSE: {results['rmse']:.2f} minutes")
    print(f"Test R2 Score: {results['r2_score']:.4f}")
