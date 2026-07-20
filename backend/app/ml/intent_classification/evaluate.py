"""
Evaluation script for the intent classification model.

Loads the best checkpoint saved by `train.py`, runs it against the
held-out test split, computes classification metrics, and persists a
metrics report via `ArtifactStore`.

Usage:
    python -m app.ml.intent_classification.evaluate
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.metrics import classification_metrics
from app.ml.intent_classification.dataset import IntentDataset
from app.ml.intent_classification.model import build_model
from app.ml.intent_classification.train import load_config

logger = get_logger(__name__)


def evaluate() -> dict:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    processed_dir = project_root / config["processed_dir"]
    device = torch.device("cpu")

    store = ArtifactStore(config["model_name"])
    metadata = store.load_metadata()
    base_transformer = metadata.get("base_transformer", config["base_transformer"])

    tokenizer = AutoTokenizer.from_pretrained(base_transformer)
    test_df = pd.read_csv(processed_dir / "test.csv")
    test_dataset = IntentDataset(test_df, tokenizer, max_length=config["max_sequence_length"])
    test_loader = DataLoader(test_dataset, batch_size=config["batch_size"], shuffle=False)

    model = build_model(base_transformer, config["num_labels"]).to(device)
    model.load_state_dict(store.load_torch_state(map_location="cpu"))
    model.eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=-1).cpu().numpy()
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
