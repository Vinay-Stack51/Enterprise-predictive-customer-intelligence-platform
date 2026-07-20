"""
Preprocessing pipeline for the emotion detection dataset.

Reads the raw `text,label` CSV, cleans text, encodes labels to integer
ids, performs a stratified train/val/test split, and writes the three
resulting CSVs to `processed_dir`. Also persists the fitted
`LabelEncoder` via `ArtifactStore` so `infer.py` can decode predictions
back to human-readable emotion names.

Usage:
    python -m app.ml.emotion_detection.preprocess
"""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.text_utils import clean_text

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def preprocess() -> None:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]  # backend/app/ml/emotion_detection -> project root
    raw_path = project_root / config["raw_data_path"]
    processed_dir = project_root / config["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading raw emotion dataset", extra={"path": str(raw_path)})
    df = pd.read_csv(raw_path)
    df = df.dropna(subset=["text", "label"]).drop_duplicates(subset=["text"])
    df["text"] = df["text"].astype(str).apply(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    label_encoder = LabelEncoder()
    label_encoder.fit(config["labels"])
    df["label_id"] = label_encoder.transform(df["label"])

    train_df, temp_df = train_test_split(
        df,
        train_size=config["train_split"],
        stratify=df["label_id"],
        random_state=config["random_seed"],
    )
    relative_val_size = config["val_split"] / (config["val_split"] + config["test_split"])
    val_df, test_df = train_test_split(
        temp_df,
        train_size=relative_val_size,
        stratify=temp_df["label_id"],
        random_state=config["random_seed"],
    )

    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    store = ArtifactStore(config["model_name"])
    store.save_object(label_encoder, store.label_encoder_path)

    logger.info(
        "Preprocessing complete",
        extra={
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "classes": list(label_encoder.classes_),
        },
    )


if __name__ == "__main__":
    preprocess()
