"""
Test suite for the satisfaction prediction ML pipeline (regression).

No external network dependency, so these tests exercise the real
trained artifacts directly.
"""

import numpy as np
import pytest
import torch

from app.ml.satisfaction_prediction.dataset import SatisfactionDataset
from app.ml.satisfaction_prediction.model import SatisfactionMLP, build_model


@pytest.fixture
def sample_features() -> np.ndarray:
    rng = np.random.default_rng(11)
    return rng.normal(size=(8, 10)).astype(np.float32)


@pytest.fixture
def sample_targets() -> np.ndarray:
    rng = np.random.default_rng(11)
    return rng.normal(size=(8,)).astype(np.float32)


class TestSatisfactionDataset:
    def test_dataset_length(self, sample_features, sample_targets):
        dataset = SatisfactionDataset(sample_features, sample_targets)
        assert len(dataset) == 8

    def test_dataset_item_shapes(self, sample_features, sample_targets):
        dataset = SatisfactionDataset(sample_features, sample_targets)
        item = dataset[0]
        assert item["features"].shape == (10,)
        assert item["target"].dim() == 0

    def test_dataset_dtypes(self, sample_features, sample_targets):
        dataset = SatisfactionDataset(sample_features, sample_targets)
        item = dataset[0]
        assert item["features"].dtype == torch.float32
        assert item["target"].dtype == torch.float32


class TestSatisfactionMLP:
    def test_forward_pass_output_shape(self, sample_features):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.1)
        model.eval()
        x = torch.tensor(sample_features)
        preds = model(x)
        assert preds.shape == (8,)

    def test_model_produces_finite_predictions(self, sample_features):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.1)
        model.eval()
        x = torch.tensor(sample_features)
        preds = model(x)
        assert torch.isfinite(preds).all()

    def test_model_is_trainable_single_step_reduces_loss(self, sample_features, sample_targets):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.0)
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
        model = SatisfactionMLP(input_dim=6, hidden_dims=[32, 16], dropout=0.1)
        linear_layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        assert len(linear_layers) == 3


class TestSatisfactionInferenceOnRealArtifacts:
    """Runs against the real trained checkpoint produced by `train.py` in this milestone."""

    def test_predict_returns_score_within_valid_range(self):
        from app.ml.satisfaction_prediction.infer import SatisfactionPredictionModel

        model = SatisfactionPredictionModel()
        result = model.predict(
            {
                "emotion_intensity": 0.4,
                "sentiment_score": 0.1,
                "resolution_time_minutes": 30.0,
                "escalated": 0,
                "agent_seniority_months": 24,
                "previous_interactions_count": 2,
                "intent": "billing_inquiry",
                "complaint_severity": "medium",
                "account_tier": "premium",
            }
        )
        assert 1.0 <= result["predicted_score"] <= 5.0
        assert 0.0 <= result["confidence"] <= 1.0

    def test_good_outcome_predicts_higher_score_than_bad_outcome(self):
        from app.ml.satisfaction_prediction.infer import SatisfactionPredictionModel

        model = SatisfactionPredictionModel()
        good = model.predict(
            {
                "emotion_intensity": 0.05,
                "sentiment_score": 0.8,
                "resolution_time_minutes": 5.0,
                "escalated": 0,
                "agent_seniority_months": 100,
                "previous_interactions_count": 0,
                "intent": "account_access",
                "complaint_severity": "low",
                "account_tier": "enterprise",
            }
        )
        bad = model.predict(
            {
                "emotion_intensity": 0.95,
                "sentiment_score": -0.9,
                "resolution_time_minutes": 120.0,
                "escalated": 1,
                "agent_seniority_months": 2,
                "previous_interactions_count": 8,
                "intent": "complaint",
                "complaint_severity": "critical",
                "account_tier": "standard",
            }
        )
        assert good["predicted_score"] > bad["predicted_score"]
