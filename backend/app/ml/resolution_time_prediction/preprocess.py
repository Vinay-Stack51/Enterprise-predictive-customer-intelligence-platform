"""
Preprocessing pipeline for the resolution time prediction dataset.

Fits a `ColumnTransformer` on input features (StandardScaler + OneHotEncoder)
and a separate `StandardScaler` on the continuous target, so the model
trains on a well-scaled regression target. Both are persisted via
`ArtifactStore`; `infer.py` reuses them for consistent train/serve
feature engineering and to inverse-transform predictions back into
interpretable minutes.

Usage:
    python -m app.ml.resolution_time_prediction.preprocess
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ]
    )


def preprocess() -> None:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    raw_path = project_root / config["raw_data_path"]
    processed_dir = project_root / config["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    numeric_features = config["numeric_features"]
    categorical_features = config["categorical_features"]
    target = config["target"]

    logger.info("Loading raw resolution time dataset", extra={"path": str(raw_path)})
    df = pd.read_csv(raw_path)
    df = df.dropna(subset=numeric_features + categorical_features + [target]).reset_index(drop=True)

    train_df, temp_df = train_test_split(
        df, train_size=config["train_split"], random_state=config["random_seed"]
    )
    relative_val_size = config["val_split"] / (config["val_split"] + config["test_split"])
    val_df, test_df = train_test_split(
        temp_df, train_size=relative_val_size, random_state=config["random_seed"]
    )

    preprocessor = _build_preprocessor(numeric_features, categorical_features)
    X_train = preprocessor.fit_transform(train_df[numeric_features + categorical_features])
    X_val = preprocessor.transform(val_df[numeric_features + categorical_features])
    X_test = preprocessor.transform(test_df[numeric_features + categorical_features])

    target_scaler = StandardScaler()
    y_train = target_scaler.fit_transform(train_df[[target]]).astype(np.float32).ravel()
    y_val = target_scaler.transform(val_df[[target]]).astype(np.float32).ravel()
    y_test_raw = test_df[target].to_numpy(dtype=np.float32)
    y_test = target_scaler.transform(test_df[[target]]).astype(np.float32).ravel()

    np.savez(processed_dir / "train.npz", X=X_train, y=y_train)
    np.savez(processed_dir / "val.npz", X=X_val, y=y_val)
    np.savez(processed_dir / "test.npz", X=X_test, y=y_test, y_raw=y_test_raw)

    store = ArtifactStore(config["model_name"])
    store.save_object(preprocessor, store.preprocessor_path)
    store.save_object(target_scaler, store.target_scaler_path)
    store.save_metadata(
        {
            "input_dim": int(X_train.shape[1]),
            "numeric_features": numeric_features,
            "categorical_features": categorical_features,
            "target": target,
        }
    )

    logger.info(
        "Preprocessing complete",
        extra={
            "train_rows": len(train_df),
            "val_rows": len(val_df),
            "test_rows": len(test_df),
            "input_dim": int(X_train.shape[1]),
            "target_mean_minutes": float(train_df[target].mean()),
        },
    )


if __name__ == "__main__":
    preprocess()
