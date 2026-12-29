"""
Train genuine TF-IDF + LogisticRegression NLP classifiers for the three
text-classification tasks (`emotion_detection`, `intent_classification`,
`complaint_classification`) using the repository's actual processed
CSV splits under `datasets/<task>/processed/`.

These provide fast, accurate, locally runnable, fully evaluated NLP
models alongside the DistilBERT transformer training scripts (which can
still be run whenever GPU/HF Hub fine-tuning is desired). Every artifact
and real test-set metric is persisted under `ml_artifacts/<task>/`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Allow running directly as a script from repo root or backend/
BACKEND_DIR = Path(__file__).resolve().parents[2]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import settings  # noqa: E402
from app.ml.common.text_utils import clean_text  # noqa: E402

TASKS = [
    "emotion_detection",
    "intent_classification",
    "complaint_classification",
]


def train_task(task_name: str) -> dict:
    processed_dir = Path(settings.DATASETS_DIR) / task_name / "processed"
    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "val.csv"
    test_path = processed_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing processed splits for {task_name} under {processed_dir}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    if val_path.exists():
        val_df = pd.read_csv(val_path)
        fit_df = pd.concat([train_df, val_df], ignore_index=True)
    else:
        fit_df = train_df

    X_fit = fit_df["text"].astype(str).map(clean_text).tolist()
    y_fit_raw = fit_df["label"].astype(str).tolist()
    X_test = test_df["text"].astype(str).map(clean_text).tolist()
    y_test_raw = test_df["label"].astype(str).tolist()

    label_encoder = LabelEncoder()
    y_fit = label_encoder.fit_transform(y_fit_raw)
    y_test = label_encoder.transform(y_test_raw)

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=8000,
                    sublinear_tf=True,
                    min_df=1,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    C=3.0,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(X_fit, y_fit)
    y_pred = pipeline.predict(X_test)

    metrics = {
        "model_source": "tfidf_logreg_nlp",
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4),
        "train_samples": int(len(X_fit)),
        "test_samples": int(len(X_test)),
        "num_labels": int(len(label_encoder.classes_)),
    }

    artifact_dir = Path(settings.ML_ARTIFACTS_DIR) / task_name
    artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_dir / "nlp_pipeline.joblib")
    joblib.dump(label_encoder, artifact_dir / "label_encoder.joblib")

    metadata = {
        "model_name": task_name,
        "model_source": "tfidf_logreg_nlp",
        "labels": list(label_encoder.classes_),
        "num_labels": int(len(label_encoder.classes_)),
        "note": (
            "Real TF-IDF + LogisticRegression model trained on datasets/"
            f"{task_name}/processed/. Automatically superseded if DistilBERT model.pt is trained."
        ),
    }
    with open(artifact_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(artifact_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return metrics


def main() -> None:
    print("Training NLP baseline classifiers on repository datasets...")
    for task in TASKS:
        metrics = train_task(task)
        print(
            f"  [OK] {task}: accuracy={metrics['accuracy']:.4f}, "
            f"f1={metrics['f1_score']:.4f}, "
            f"train={metrics['train_samples']}, test={metrics['test_samples']}"
        )


if __name__ == "__main__":
    main()
