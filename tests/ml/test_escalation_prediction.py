"""
Test suite for the escalation prediction ML pipeline.

Unlike the transformer-based models, this pipeline has no external
network dependency (pure PyTorch + scikit-learn), so these tests
exercise the real trained artifacts directly.
"""

import numpy as np
import pytest
import torch

from app.ml.escalation_prediction.dataset import EscalationDataset
from app.ml.escalation_prediction.model import EscalationMLP, build_model


@pytest.fixture
def sample_features() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.normal(size=(8, 10)).astype(np.float32)


@pytest.fixture
def sample_labels() -> np.ndarray:
    return np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.float32)


class TestEscalationDataset:
    def test_dataset_length(self, sample_features, sample_labels):
        dataset = EscalationDataset(sample_features, sample_labels)
        assert len(dataset) == 8

    def test_dataset_item_shapes(self, sample_features, sample_labels):
        dataset = EscalationDataset(sample_features, sample_labels)
        item = dataset[0]
        assert item["features"].shape == (10,)
        assert item["label"].dim() == 0

    def test_dataset_dtypes(self, sample_features, sample_labels):
        dataset = EscalationDataset(sample_features, sample_labels)
        item = dataset[0]
        assert item["features"].dtype == torch.float32
        assert item["label"].dtype == torch.float32


class TestEscalationMLP:
    def test_forward_pass_output_shape(self, sample_features):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.2)
        model.eval()
        x = torch.tensor(sample_features)
        logits = model(x)
        assert logits.shape == (8,)

    def test_model_produces_finite_logits(self, sample_features):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.2)
        model.eval()
        x = torch.tensor(sample_features)
        logits = model(x)
        assert torch.isfinite(logits).all()

    def test_model_is_trainable_single_step_reduces_loss(self, sample_features, sample_labels):
        model = build_model(input_dim=10, hidden_dims=[16, 8], dropout=0.0)
        criterion = torch.nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        x = torch.tensor(sample_features)
        y = torch.tensor(sample_labels)

        model.train()
        losses = []
        for _ in range(20):
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        assert losses[-1] < losses[0]

    def test_architecture_layer_count_matches_config(self):
        model = EscalationMLP(input_dim=5, hidden_dims=[32, 16, 8], dropout=0.1)
        linear_layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        # 3 hidden linear layers + 1 output layer = 4
        assert len(linear_layers) == 4


class TestEscalationInferenceOnRealArtifacts:
    """
    These tests run against the real trained checkpoint produced by
    `train.py` in this milestone (no mocking needed — this pipeline has
    no external network dependency).
    """

    def test_predict_high_risk_case_returns_valid_output(self):
        from app.ml.escalation_prediction.infer import EscalationPredictionModel

        model = EscalationPredictionModel()
        result = model.predict(
            {
                "tenure_months": 5,
                "account_tier": "standard",
                "lifetime_value": 500.0,
                "emotion_intensity": 0.9,
                "sentiment_score": -0.8,
                "complaint_severity": "critical",
                "call_duration_seconds": 3000,
                "previous_escalations_count": 4,
                "intent": "complaint",
                "agent_seniority": "junior",
            }
        )
        assert result["label"] in {"escalation_likely", "no_escalation"}
        assert 0.0 <= result["probability"] <= 1.0
        assert 0.0 <= result["confidence"] <= 1.0

    def test_predict_low_risk_case_has_lower_probability_than_high_risk(self):
        from app.ml.escalation_prediction.infer import EscalationPredictionModel

        model = EscalationPredictionModel()
        high_risk = model.predict(
            {
                "tenure_months": 5,
                "account_tier": "standard",
                "lifetime_value": 500.0,
                "emotion_intensity": 0.9,
                "sentiment_score": -0.8,
                "complaint_severity": "critical",
                "call_duration_seconds": 3000,
                "previous_escalations_count": 4,
                "intent": "complaint",
                "agent_seniority": "junior",
            }
        )
        low_risk = model.predict(
            {
                "tenure_months": 60,
                "account_tier": "enterprise",
                "lifetime_value": 40000.0,
                "emotion_intensity": 0.05,
                "sentiment_score": 0.7,
                "complaint_severity": "low",
                "call_duration_seconds": 120,
                "previous_escalations_count": 0,
                "intent": "general_inquiry",
                "agent_seniority": "senior",
            }
        )
        assert high_risk["probability"] > low_risk["probability"]
