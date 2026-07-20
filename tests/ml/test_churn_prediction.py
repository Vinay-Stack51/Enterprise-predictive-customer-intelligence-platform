"""
Test suite for the churn prediction ML pipeline.

No external network dependency (pure PyTorch + scikit-learn), so these
tests exercise the real trained artifacts directly, mirroring
`tests/ml/test_escalation_prediction.py`.
"""

import numpy as np
import pytest
import torch

from app.ml.churn_prediction.dataset import ChurnDataset
from app.ml.churn_prediction.model import ChurnMLP, build_model


@pytest.fixture
def sample_features() -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.normal(size=(8, 10)).astype(np.float32)


@pytest.fixture
def sample_labels() -> np.ndarray:
    return np.array([0, 1, 0, 0, 1, 1, 0, 1], dtype=np.float32)


class TestChurnDataset:
    def test_dataset_length(self, sample_features, sample_labels):
        dataset = ChurnDataset(sample_features, sample_labels)
        assert len(dataset) == 8

    def test_dataset_item_shapes(self, sample_features, sample_labels):
        dataset = ChurnDataset(sample_features, sample_labels)
        item = dataset[0]
        assert item["features"].shape == (10,)
        assert item["label"].dim() == 0

    def test_dataset_dtypes(self, sample_features, sample_labels):
        dataset = ChurnDataset(sample_features, sample_labels)
        item = dataset[0]
        assert item["features"].dtype == torch.float32
        assert item["label"].dtype == torch.float32


class TestChurnMLP:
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
        model = ChurnMLP(input_dim=5, hidden_dims=[32, 16, 8], dropout=0.1)
        linear_layers = [m for m in model.network if isinstance(m, torch.nn.Linear)]
        assert len(linear_layers) == 4


class TestChurnInferenceOnRealArtifacts:
    """Runs against the real trained checkpoint produced by `train.py` in this milestone."""

    def test_predict_high_risk_case_returns_valid_output(self):
        from app.ml.churn_prediction.infer import ChurnPredictionModel

        model = ChurnPredictionModel()
        result = model.predict(
            {
                "tenure_months": 3,
                "account_tier": "standard",
                "lifetime_value": 300.0,
                "complaint_count_last_90_days": 5,
                "avg_satisfaction_score": 1.2,
                "escalation_count_last_90_days": 3,
                "support_call_frequency": 15,
                "days_since_last_interaction": 150,
                "contract_type": "monthly",
                "payment_delay_count": 4,
            }
        )
        assert result["label"] in {"churn_likely", "retained"}
        assert 0.0 <= result["probability"] <= 1.0
        assert 0.0 <= result["confidence"] <= 1.0

    def test_predict_low_risk_case_has_lower_probability_than_high_risk(self):
        from app.ml.churn_prediction.infer import ChurnPredictionModel

        model = ChurnPredictionModel()
        high_risk = model.predict(
            {
                "tenure_months": 3,
                "account_tier": "standard",
                "lifetime_value": 300.0,
                "complaint_count_last_90_days": 5,
                "avg_satisfaction_score": 1.2,
                "escalation_count_last_90_days": 3,
                "support_call_frequency": 15,
                "days_since_last_interaction": 150,
                "contract_type": "monthly",
                "payment_delay_count": 4,
            }
        )
        low_risk = model.predict(
            {
                "tenure_months": 80,
                "account_tier": "enterprise",
                "lifetime_value": 38000.0,
                "complaint_count_last_90_days": 0,
                "avg_satisfaction_score": 4.8,
                "escalation_count_last_90_days": 0,
                "support_call_frequency": 1,
                "days_since_last_interaction": 5,
                "contract_type": "multi_year",
                "payment_delay_count": 0,
            }
        )
        assert high_risk["probability"] > low_risk["probability"]
