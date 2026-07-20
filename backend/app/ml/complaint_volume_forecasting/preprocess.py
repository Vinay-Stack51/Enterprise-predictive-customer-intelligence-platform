"""
Preprocessing pipeline for the complaint volume forecasting dataset.

Unlike the tabular models (Milestones 8-11), this uses a **time-ordered
split** (no shuffling/stratification) and constructs sliding-window
sequences: each example is `lookback_window` consecutive days of
`(scaled_complaint_count, sin(day_of_week), cos(day_of_week))`
predicting the next day's scaled complaint count. The complaint-count
scaler is fit only on the training portion of the series to avoid
leaking future statistics into the training distribution, then applied
to the entire series before windowing.

Usage:
    python -m app.ml.complaint_volume_forecasting.preprocess
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import StandardScaler

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def load_config() -> dict:
    with open(_CONFIG_PATH) as f:
        return yaml.safe_load(f)


def _add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    return df


def _build_windows(
    series: np.ndarray, lookback: int, start_idx: int, end_idx: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build (X, y) sliding windows for target indices in [start_idx, end_idx).
    Each window's input may look back into data before `start_idx` (this is
    standard practice for time-series forecasting splits — only the
    *target* index determines which split an example belongs to).
    """
    X, y = [], []
    for target_idx in range(max(start_idx, lookback), end_idx):
        window = series[target_idx - lookback : target_idx]
        X.append(window)
        y.append(series[target_idx, 0])  # column 0 is scaled complaint_count
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def preprocess() -> None:
    config = load_config()
    project_root = Path(__file__).resolve().parents[4]
    raw_path = project_root / config["raw_data_path"]
    processed_dir = project_root / config["processed_dir"]
    processed_dir.mkdir(parents=True, exist_ok=True)

    lookback = config["lookback_window"]
    target = config["target"]

    logger.info("Loading raw complaint volume series", extra={"path": str(raw_path)})
    df = pd.read_csv(raw_path).sort_values("date").reset_index(drop=True)
    df = _add_calendar_features(df)

    n = len(df)
    train_end = int(n * config["train_ratio"])
    val_end = train_end + int(n * config["val_ratio"])

    scaler = StandardScaler()
    scaler.fit(df.loc[: train_end - 1, [target]])

    scaled_target = scaler.transform(df[[target]]).ravel()
    series = np.column_stack([scaled_target, df["dow_sin"].to_numpy(), df["dow_cos"].to_numpy()])

    X_train, y_train = _build_windows(series, lookback, 0, train_end)
    X_val, y_val = _build_windows(series, lookback, train_end, val_end)
    X_test, y_test = _build_windows(series, lookback, val_end, n)

    y_test_raw = df[target].to_numpy(dtype=np.float32)[max(val_end, lookback) : n]

    np.savez(processed_dir / "train.npz", X=X_train, y=y_train)
    np.savez(processed_dir / "val.npz", X=X_val, y=y_val)
    np.savez(processed_dir / "test.npz", X=X_test, y=y_test, y_raw=y_test_raw)

    store = ArtifactStore(config["model_name"])
    store.save_object(scaler, store.target_scaler_path)
    store.save_metadata(
        {
            "lookback_window": lookback,
            "input_size": series.shape[1],
            "target": target,
            "train_days": int(train_end),
            "val_days": int(val_end - train_end),
            "test_days": int(n - val_end),
        }
    )

    logger.info(
        "Preprocessing complete",
        extra={
            "total_days": n,
            "train_windows": len(X_train),
            "val_windows": len(X_val),
            "test_windows": len(X_test),
        },
    )


if __name__ == "__main__":
    preprocess()
