"""
Test suite for the resolution time prediction ML pipeline (regression).

No external network dependency, so these tests exercise the real
trained artifacts directly.
"""

import numpy as np
import pytest
import torch

from app.ml.resolution_time_prediction.dataset import ResolutionTimeDataset
from app.ml.resolution_time_prediction.model import ResolutionTimeMLP, build_model


@pytest.fixture
def sample_features() -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.normal(size=(8, 12)).astype(np.float32)


@pytest.fixture
def sample_targets() -> np.ndarray:
    rng = np.random.default_rng(3)
    return rng.normal(size=(8,)).astype(np.float32)


class TestResolutionTimeDataset:
    def test_dataset_length(self, sample_features, sample_targets):
        dataset = ResolutionTimeDataset(sample_features, sample_targets)
        assert len(dataset) == 8

    def test_dataset_item_shapes(self, sample_features, sample_targets):
        dataset = ResolutionTimeDataset(sample_features, sample_targets)
        item = dataset[0]
        assert item["features"].shape == (12,)
        assert item["target"].dim() == 0

    def test_dataset_dtypes(self, sample_features, sample_targets):
        dataset = ResolutionTimeDataset(sample_features, sample_targets)
        item = dataset[0]
        assert item["features"].dtype == torch.float32
        assert item["target"].dtype == torch.float32


class TestResolutionTimeMLP:
    def test_forward_pass_output_shape(self, sample_features):
        model = build_model(input_dim=12, hidden_dims=[16, 8], dropout=0.1)
        model.eval()
        x = torch.tensor(sample_features)
        preds = model(x)
        assert preds.shape == (8,)

    def test_model_produces_finite_predictions(self, sample_features):
        model = build_model(input_dim=12, hidden_dims=[16, 8], dropout=0.1)
        model.eval()
        x = torch.tensor(sample_features)
        preds = model(x)
        assert torch.isfinite(preds).all()

    def test_model_is_trainable_single_step_reduces_loss(self, sample_features, sample_targets):
        model = build_model(input_dim=12, hidden_dims=[16, 8], dropout=0.0)
        criterion = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        x = torch.tensor(sample_features)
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

    def test_architecture_layer_count_matches_config(self):
        model = ResolutionTimeMLP(input_dim=6, hidden_dims=[32, 16], dropout=0.1)
        linear_layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        assert len(linear_layers) == 3


class TestResolutionTimeInferenceOnRealArtifacts:
    """Runs against the real trained checkpoint produced by `train.py` in this milestone."""

    def test_predict_returns_positive_minutes(self):
        from app.ml.resolution_time_prediction.infer import ResolutionTimePredictionModel

        model = ResolutionTimePredictionModel()
        result = model.predict(
            {
                "emotion_intensity": 0.5,
                "agent_seniority_months": 24,
                "previous_interactions_count": 2,
                "issue_complexity_score": 5.0,
                "intent": "technical_support",
                "complaint_severity": "medium",
                "account_tier": "premium",
                "channel": "phone",
            }
        )
        assert result["predicted_minutes"] >= 0.0
        assert 0.0 <= result["confidence"] <= 1.0

    def test_complex_case_predicts_longer_than_simple_case(self):
        from app.ml.resolution_time_prediction.infer import ResolutionTimePredictionModel

        model = ResolutionTimePredictionModel()
        simple_case = model.predict(
            {
                "emotion_intensity": 0.05,
                "agent_seniority_months": 100,
                "previous_interactions_count": 0,
                "issue_complexity_score": 1.0,
                "intent": "account_access",
                "complaint_severity": "low",
                "account_tier": "enterprise",
                "channel": "voip",
            }
        )
        complex_case = model.predict(
            {
                "emotion_intensity": 0.9,
                "agent_seniority_months": 2,
                "previous_interactions_count": 10,
                "issue_complexity_score": 9.5,
                "intent": "technical_support",
                "complaint_severity": "critical",
                "account_tier": "standard",
                "channel": "phone",
            }
        )
        assert complex_case["predicted_minutes"] > simple_case["predicted_minutes"]
