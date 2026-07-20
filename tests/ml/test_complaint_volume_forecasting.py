"""
Test suite for the complaint volume forecasting ML pipeline
(time-series LSTM regression).

No external network dependency, so these tests exercise the real
trained artifacts directly.
"""

from datetime import date, timedelta

import numpy as np
import pytest
import torch

from app.ml.complaint_volume_forecasting.dataset import ComplaintVolumeDataset
from app.ml.complaint_volume_forecasting.model import ComplaintVolumeLSTM, build_model


@pytest.fixture
def sample_sequences() -> np.ndarray:
    rng = np.random.default_rng(5)
    return rng.normal(size=(6, 14, 3)).astype(np.float32)


@pytest.fixture
def sample_targets() -> np.ndarray:
    rng = np.random.default_rng(5)
    return rng.normal(size=(6,)).astype(np.float32)


class TestComplaintVolumeDataset:
    def test_dataset_length(self, sample_sequences, sample_targets):
        dataset = ComplaintVolumeDataset(sample_sequences, sample_targets)
        assert len(dataset) == 6

    def test_dataset_item_shapes(self, sample_sequences, sample_targets):
        dataset = ComplaintVolumeDataset(sample_sequences, sample_targets)
        item = dataset[0]
        assert item["sequence"].shape == (14, 3)
        assert item["target"].dim() == 0

    def test_dataset_dtypes(self, sample_sequences, sample_targets):
        dataset = ComplaintVolumeDataset(sample_sequences, sample_targets)
        item = dataset[0]
        assert item["sequence"].dtype == torch.float32
        assert item["target"].dtype == torch.float32


class TestComplaintVolumeLSTM:
    def test_forward_pass_output_shape(self, sample_sequences):
        model = build_model(input_size=3, hidden_size=16, num_layers=2, dropout=0.1)
        model.eval()
        x = torch.tensor(sample_sequences)
        preds = model(x)
        assert preds.shape == (6,)

    def test_model_produces_finite_predictions(self, sample_sequences):
        model = build_model(input_size=3, hidden_size=16, num_layers=2, dropout=0.1)
        model.eval()
        x = torch.tensor(sample_sequences)
        preds = model(x)
        assert torch.isfinite(preds).all()

    def test_model_is_trainable_single_step_reduces_loss(self, sample_sequences, sample_targets):
        model = build_model(input_size=3, hidden_size=16, num_layers=1, dropout=0.0)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        x = torch.tensor(sample_sequences)
        y = torch.tensor(sample_targets)

        model.train()
        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0]

    def test_single_layer_lstm_accepts_zero_dropout(self):
        # nn.LSTM warns/errors if dropout > 0 with num_layers == 1; our
        # build_model must handle this gracefully (dropout forced to 0.0).
        model = ComplaintVolumeLSTM(input_size=3, hidden_size=8, num_layers=1, dropout=0.5)
        assert model.lstm.dropout == 0.0


class TestComplaintVolumeInferenceOnRealArtifacts:
    """Runs against the real trained checkpoint produced by `train.py` in this milestone."""

    @pytest.fixture
    def synthetic_history(self) -> list[dict]:
        start = date(2026, 1, 1)
        history = []
        for i in range(20):
            d = start + timedelta(days=i)
            # Simple weekly pattern: higher counts on weekdays
            count = 60.0 if d.weekday() < 5 else 30.0
            history.append({"date": d.isoformat(), "complaint_count": count})
        return history

    def test_predict_single_day_forecast_shape(self, synthetic_history):
        from app.ml.complaint_volume_forecasting.infer import ComplaintVolumeForecastingModel

        model = ComplaintVolumeForecastingModel()
        result = model.predict(synthetic_history, forecast_days=1)
        assert len(result["forecast"]) == 1
        assert result["forecast"][0]["predicted_count"] >= 0.0

    def test_predict_multi_day_forecast_has_correct_length_and_dates(self, synthetic_history):
        from app.ml.complaint_volume_forecasting.infer import ComplaintVolumeForecastingModel

        model = ComplaintVolumeForecastingModel()
        result = model.predict(synthetic_history, forecast_days=5)
        assert len(result["forecast"]) == 5

        last_history_date = date.fromisoformat(synthetic_history[-1]["date"])
        expected_dates = [
            (last_history_date + timedelta(days=i + 1)).isoformat() for i in range(5)
        ]
        actual_dates = [day["date"] for day in result["forecast"]]
        assert actual_dates == expected_dates

    def test_predict_raises_with_insufficient_history(self):
        from app.ml.complaint_volume_forecasting.infer import ComplaintVolumeForecastingModel

        model = ComplaintVolumeForecastingModel()
        short_history = [{"date": "2026-01-01", "complaint_count": 40.0}]
        with pytest.raises(ValueError):
            model.predict(short_history, forecast_days=1)
