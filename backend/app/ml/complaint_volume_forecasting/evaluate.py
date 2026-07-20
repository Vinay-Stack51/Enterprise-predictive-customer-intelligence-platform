"""
Evaluation script for the complaint volume forecasting model.

Loads the best checkpoint, runs it against the held-out (chronologically
final) test windows, inverse-transforms predictions back to raw
complaint counts, and computes regression metrics.

Usage:
    python -m app.ml.complaint_volume_forecasting.evaluate
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import regression_metrics
from app.ml.complaint_volume_forecasting.dataset import ComplaintVolumeDataset
from app.ml.complaint_volume_forecasting.model import build_model
from app.ml.complaint_volume_forecasting.train import load_config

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
    test_dataset = ComplaintVolumeDataset(test_data["X"], test_data["y"])
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = build_model(
        metadata["input_size"],
        metadata.get("hidden_size", config["hidden_size"]),
        metadata.get("num_layers", config["num_layers"]),
        metadata.get("dropout", config["dropout"]),
    ).to(device)
    model.load_state_dict(store.load_torch_state(map_location="cpu"))
    model.eval()

    all_preds_scaled = []
    with torch.no_grad():
        for batch in test_loader:
            sequences = batch["sequence"].to(device)
            preds = model(sequences)
            all_preds_scaled.extend(preds.cpu().numpy().tolist())

    preds_scaled = np.array(all_preds_scaled).reshape(-1, 1)
    preds_counts = target_scaler.inverse_transform(preds_scaled).ravel()
    preds_counts = np.clip(preds_counts, a_min=0.0, a_max=None)

    metrics = regression_metrics(y_raw, preds_counts)
    store.save_metrics(metrics)
    logger.info(
        "Evaluation complete",
        extra={"test_mae": metrics["mae"], "test_rmse": metrics["rmse"], "test_r2": metrics["r2_score"]},
    )
    return metrics


if __name__ == "__main__":
    results = evaluate()
    print(f"Test MAE: {results['mae']:.2f} complaints/day")
    print(f"Test RMSE: {results['rmse']:.2f} complaints/day")
    print(f"Test R2 Score: {results['r2_score']:.4f}")
