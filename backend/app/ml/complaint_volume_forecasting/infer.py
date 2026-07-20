"""
Inference wrapper for the complaint volume forecasting model.

Implements `BaseInferenceModel`. Accepts recent daily complaint-count
history and forecasts one or more days ahead. Multi-day forecasts are
produced iteratively: each predicted day is fed back into the input
window (dropping the oldest day) to predict the following day.
"""

import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from app.core.logging import get_logger
from app.ml.common.artifact_store import ArtifactStore
from app.ml.common.base_model import BaseInferenceModel
from app.ml.complaint_volume_forecasting.model import build_model

logger = get_logger(__name__)

_CONFIG_PATH = Path(__file__).parent / "config.yaml"


def _dow_features(d: date) -> tuple[float, float]:
    dow = d.weekday()
    return math.sin(2 * math.pi * dow / 7.0), math.cos(2 * math.pi * dow / 7.0)


class ComplaintVolumeForecastingModel(BaseInferenceModel):
    """Lazy-loaded LSTM forecaster predicting future daily complaint volume."""

    def __init__(self) -> None:
        self.config: dict[str, Any] = {}
        self.metadata: dict[str, Any] = {}
        self.model = None
        self.target_scaler = None
        self.device = torch.device("cpu")

    def _load_config(self) -> dict:
        with open(_CONFIG_PATH) as f:
            return yaml.safe_load(f)

    def load(self) -> None:
        self.config = self._load_config()
        store = ArtifactStore(self.config["model_name"])
        self.metadata = store.load_metadata()

        logger.info(
            "Loading complaint volume forecasting model",
            extra={"lookback_window": self.metadata.get("lookback_window")},
        )

        self.model = build_model(
            self.metadata.get("input_size", self.config["input_size"]),
            self.metadata.get("hidden_size", self.config["hidden_size"]),
            self.metadata.get("num_layers", self.config["num_layers"]),
            self.metadata.get("dropout", self.config["dropout"]),
        )
        self.model.load_state_dict(store.load_torch_state(map_location="cpu"))
        self.model.to(self.device)
        self.model.eval()
        self.target_scaler = store.load_object(store.target_scaler_path)

        logger.info("Complaint volume forecasting model loaded successfully")

    def predict(
        self, history: list[dict[str, Any]], forecast_days: int = 1, **kwargs: Any
    ) -> dict[str, Any]:
        """
        Forecast future daily complaint volume.

        Args:
            history: chronologically ordered list of at least
                `lookback_window` most recent days, each a dict with keys
                `date` (ISO string "YYYY-MM-DD") and `complaint_count` (number).
            forecast_days: how many days ahead to forecast (>= 1).

        Returns:
            dict with key `forecast`: a list of
            `{"date": ISO string, "predicted_count": float}` dicts, one per
            forecasted day, in chronological order.
        """
        self.ensure_loaded()

        lookback = self.metadata["lookback_window"]
        if len(history) < lookback:
            raise ValueError(
                f"At least {lookback} days of history are required, got {len(history)}"
            )

        recent = history[-lookback:]
        counts = pd.DataFrame(
            {self.metadata["target"]: [row["complaint_count"] for row in recent]}
        )
        scaled_counts = self.target_scaler.transform(counts).ravel()

        dates = [datetime.fromisoformat(row["date"]).date() for row in recent]
        dow_feats = [_dow_features(d) for d in dates]

        window = np.column_stack(
            [scaled_counts, [f[0] for f in dow_feats], [f[1] for f in dow_feats]]
        ).astype(np.float32)

        last_date = dates[-1]
        forecasts = []

        for step in range(forecast_days):
            x = torch.tensor(window[np.newaxis, :, :], dtype=torch.float32)
            with torch.no_grad():
                pred_scaled = self.model(x).cpu().numpy().reshape(-1, 1)

            pred_count = float(
                self.target_scaler.inverse_transform(
                    pd.DataFrame({self.metadata["target"]: pred_scaled.ravel()})
                ).ravel()[0]
            )
            pred_count = max(0.0, pred_count)

            next_date = last_date + timedelta(days=step + 1)
            forecasts.append({"date": next_date.isoformat(), "predicted_count": round(pred_count, 1)})

            # Slide the window forward: drop oldest day, append the predicted day.
            next_dow_sin, next_dow_cos = _dow_features(next_date)
            new_row = np.array([pred_scaled.item(), next_dow_sin, next_dow_cos], dtype=np.float32)
            window = np.vstack([window[1:], new_row])

        return {"forecast": forecasts}


# Module-level singleton so weights are loaded once per process.
complaint_volume_forecasting_model = ComplaintVolumeForecastingModel()
