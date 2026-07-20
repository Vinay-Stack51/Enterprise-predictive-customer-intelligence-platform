"""
Training script for the severity prediction model.

Hand-written PyTorch training loop for the tabular `SeverityMLP`: Adam
optimizer, `CrossEntropyLoss`, per-epoch validation via
`classification_metrics` (weighted F1 across 4 classes), early stopping
on validation F1, checkpointing via `ArtifactStore`.

Usage:
    python -m app.ml.severity_prediction.train
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.optim import Adam
from torch.utils.data import DataLoader

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import classification_metrics
from app.ml.severity_prediction.dataset import SeverityDataset
from app.ml.severity_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _run_epoch(model, loader, device, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            features = batch["features"].to(device)
            labels = batch["label"].to(device)

            logits = model(features)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * features.size(0)
            preds = torch.argmax(logits, dim=-1).detach().cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = classification_metrics(np.array(all_labels), np.array(all_preds))
    metrics["loss"] = avg_loss
    return metrics


def train() -> None:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device(config["device"])

    train_data = np.load(processed_dir / "train.npz")
    val_data = np.load(processed_dir / "val.npz")

    train_dataset = SeverityDataset(train_data["X"], train_data["y"])
    val_dataset = SeverityDataset(val_data["X"], val_data["y"])

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    input_dim = train_data["X"].shape[1]
    num_labels = len(config["labels"])
    model = build_model(input_dim, num_labels, config["hidden_dims"], config["dropout"]).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    store = ArtifactStore(config["model_name"])

    for epoch in range(1, config["num_epochs"] + 1):
        train_metrics = _run_epoch(model, train_loader, device, criterion, optimizer)
        val_metrics = _run_epoch(model, val_loader, device, criterion)

        logger.info(
            "Epoch complete",
            extra={
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_f1": train_metrics["f1_score"],
                "val_loss": val_metrics["loss"],
                "val_f1": val_metrics["f1_score"],
            },
        )

        if val_metrics["f1_score"] > best_val_f1:
            best_val_f1 = val_metrics["f1_score"]
            epochs_without_improvement = 0
            store.save_torch_state(model.state_dict())
            metadata = store.load_metadata()
            metadata.update(
                {
                    "hidden_dims": config["hidden_dims"],
                    "dropout": config["dropout"],
                    "best_val_f1": best_val_f1,
                    "trained_epochs": epoch,
                }
            )
            store.save_metadata(metadata)
            logger.info("New best checkpoint saved", extra={"val_f1": best_val_f1})
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["early_stopping_patience"]:
                logger.info("Early stopping triggered", extra={"epoch": epoch})
                break

    logger.info("Training complete", extra={"best_val_f1": best_val_f1})


if __name__ == "__main__":
    train()
