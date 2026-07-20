"""
Training script for the complaint classification model.

Identical training loop structure to prior models: AdamW optimizer,
linear warmup + decay LR schedule, gradient clipping, per-epoch
validation, early stopping on validation F1, checkpointing via
`ArtifactStore`.

Usage:
    python -m app.ml.complaint_classification.train
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import classification_metrics
from app.ml.complaint_classification.dataset import ComplaintDataset
from app.ml.complaint_classification.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _run_epoch(model, loader, device, optimizer=None, scheduler=None, max_grad_norm=1.0):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            logits = outputs.logits

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()

            total_loss += loss.item() * input_ids.size(0)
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
    device = torch.device(config["device"] if torch.cuda.is_available() or config["device"] == "cpu" else "cpu")

    logger.info("Loading tokenizer and datasets", extra={"base_transformer": config["base_transformer"]})
    tokenizer = AutoTokenizer.from_pretrained(config["base_transformer"])

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")

    train_dataset = ComplaintDataset(train_df, tokenizer, max_length=config["max_sequence_length"])
    val_dataset = ComplaintDataset(val_df, tokenizer, max_length=config["max_sequence_length"])

    train_loader = DataLoader(train_dataset, batch_size=config["batch_size"], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(config["base_transformer"], config["num_labels"]).to(device)

    optimizer = AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    total_steps = len(train_loader) * config["num_epochs"]
    warmup_steps = int(total_steps * config["warmup_ratio"])
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    store = ArtifactStore(config["model_name"])

    for epoch in range(1, config["num_epochs"] + 1):
        train_metrics = _run_epoch(
            model, train_loader, device, optimizer, scheduler, config["max_grad_norm"]
        )
        val_metrics = _run_epoch(model, val_loader, device)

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
            store.save_metadata(
                {
                    "base_transformer": config["base_transformer"],
                    "num_labels": config["num_labels"],
                    "max_sequence_length": config["max_sequence_length"],
                    "labels": config["labels"],
                    "best_val_f1": best_val_f1,
                    "trained_epochs": epoch,
                }
            )
            logger.info("New best checkpoint saved", extra={"val_f1": best_val_f1})
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= config["early_stopping_patience"]:
                logger.info("Early stopping triggered", extra={"epoch": epoch})
                break

    logger.info("Training complete", extra={"best_val_f1": best_val_f1})


if __name__ == "__main__":
    train()
