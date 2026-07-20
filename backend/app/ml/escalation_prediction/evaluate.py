"""
Evaluation script for the escalation prediction model.

Loads the best checkpoint, runs it against the held-out test split,
computes classification metrics plus ROC-AUC, and persists a metrics
report via `ArtifactStore`.

Usage:
    python -m app.ml.escalation_prediction.evaluate
"""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import classification_metrics
from app.ml.escalation_prediction.dataset import EscalationDataset
from app.ml.escalation_prediction.model import build_model
from app.ml.escalation_prediction.train import load_config

logger = get_logger(__name__)


def evaluate() -> dict:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device("cpu")

    store = ArtifactStore(config["model_name"])
    metadata = store.load_metadata()

    test_data = np.load(processed_dir / "test.npz")
    test_dataset = EscalationDataset(test_data["X"], test_data["y"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(
        metadata["input_dim"], metadata.get("hidden_dims", config["hidden_dims"]), metadata.get("dropout", config["dropout"])
    ).to(device)
    model.load_state_dict(store.load_torch_state(map_location="cpu"))
    model.eval()

    all_probs, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)
            logits = model(features)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    preds = (np.array(all_probs) >= 0.5).astype(int)
    metrics = classification_metrics(np.array(all_labels).astype(int), preds, average="binary")
    metrics["roc_auc"] = float(roc_auc_score(all_labels, all_probs))
    store.save_metrics(metrics)
    logger.info("Evaluation complete", extra={"test_f1": metrics["f1_score"], "test_auc": metrics["roc_auc"]})
    return metrics


if __name__ == "__main__":
    results = evaluate()
    print(f"Test Accuracy: {results['accuracy']:.4f}")
    print(f"Test F1 Score: {results['f1_score']:.4f}")
    print(f"Test ROC-AUC: {results['roc_auc']:.4f}")
