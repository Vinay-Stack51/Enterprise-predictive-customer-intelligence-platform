"""
Evaluation script for the severity prediction model.

Usage:
    python -m app.ml.severity_prediction.evaluate
"""

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import classification_metrics
from app.ml.severity_prediction.dataset import SeverityDataset
from app.ml.severity_prediction.model import build_model
from app.ml.severity_prediction.train import load_config

logger = get_logger(__name__)


def evaluate() -> dict:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device("cpu")

    store = ArtifactStore(config["model_name"])
    metadata = store.load_metadata()

    test_data = np.load(processed_dir / "test.npz")
    test_dataset = SeverityDataset(test_data["X"], test_data["y"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(
        metadata["input_dim"],
        metadata["num_labels"],
        metadata.get("hidden_dims", config["hidden_dims"]),
        metadata.get("dropout", config["dropout"]),
    ).to(device)
    model.load_state_dict(store.load_torch_state(map_location="cpu"))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            logits = model(features)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    metrics = classification_metrics(np.array(all_labels), np.array(all_preds))
    store.save_metrics(metrics)
    logger.info("Evaluation complete", extra={"test_accuracy": metrics["accuracy"], "test_f1": metrics["f1_score"]})
    return metrics


if __name__ == "__main__":
    results = evaluate()
    print(f"Test Accuracy: {results['accuracy']:.4f}")
    print(f"Test F1 Score: {results['f1_score']:.4f}")
    print(f"Test Precision: {results['precision']:.4f}")
    print(f"Test Recall: {results['recall']:.4f}")
