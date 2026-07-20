"""
Training script for the resolution time prediction model.

Hand-written PyTorch training loop for the tabular `ResolutionTimeMLP`:
Adam optimizer, `MSELoss`, per-epoch validation via `regression_metrics`
(MAE/RMSE/R2 computed on the standardized scale), early stopping on
validation RMSE, checkpointing via `ArtifactStore`.

Usage:
    python -m app.ml.resolution_time_prediction.train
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
from app.ml.common.metrics import regression_metrics
from app.ml.resolution_time_prediction.dataset import ResolutionTimeDataset
from app.ml.resolution_time_prediction.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _run_epoch(model, loader, device, criterion, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_targets = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            features = batch["features"].to(device)
            targets = batch["target"].to(device)

            preds = model(features)
            loss = criterion(preds, targets)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * features.size(0)
            all_preds.extend(preds.detach().cpu().numpy().tolist())
            all_targets.extend(targets.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = regression_metrics(np.array(all_targets), np.array(all_preds))
    metrics["loss"] = avg_loss
    return metrics


def train() -> None:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device(config["device"])

    train_data = np.load(processed_dir / "train.npz")
    val_data = np.load(processed_dir / "val.npz")

    train_dataset = ResolutionTimeDataset(train_data["X"], train_data["y"])
    val_dataset = ResolutionTimeDataset(val_data["X"], val_data["y"])

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    input_dim = train_data["X"].shape[1]
    model = build_model(input_dim, config["hidden_dims"], config["dropout"]).to(device)

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])

    best_val_rmse = float("inf")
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
                "train_rmse": train_metrics["rmse"],
                "val_loss": val_metrics["loss"],
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2_score"],
            },
        )

        if val_metrics["rmse"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse"]
            epochs_without_improvement = 0
            store.save_torch_state(model.state_dict())
            metadata = store.load_metadata()
            metadata.update(
                {
                    "hidden_dims": config["hidden_dims"],
                    "dropout": config["dropout"],
                    "best_val_rmse": best_val_rmse,
                    "trained_epochs": epoch,
                }
            )
            store.save_metadata(metadata)
            logger.info("New best checkpoint saved", extra={"val_rmse": best_val_rmse})
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["early_stopping_patience"]:
                logger.info("Early stopping triggered", extra={"epoch": epoch})
                break

    logger.info("Training complete", extra={"best_val_rmse": best_val_rmse})


if __name__ == "__main__":
    train()
