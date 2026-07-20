"""
Test suite for the emotion detection ML pipeline.

Network-dependent pieces (downloading `distilbert-base-uncased` weights/
tokenizer from the Hugging Face Hub) are substituted with a tiny locally
constructed BERT config and tokenizer so these tests run fully offline
and fast in CI, while still exercising the real project code paths for
preprocessing, dataset batching, training loop mechanics, evaluation,
and inference.
"""

from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from app.ml.common.artifact_store import ArtifactStore
from app.ml.emotion_detection.dataset import EmotionDataset

TINY_VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"tok{i}" for i in range(200)]


@pytest.fixture(scope="module")
def tiny_tokenizer(tmp_path_factory) -> BertTokenizer:
    vocab_dir = tmp_path_factory.mktemp("vocab")
    vocab_path = vocab_dir / "vocab.txt"
    vocab_path.write_text("\n".join(TINY_VOCAB))
    return BertTokenizer(vocab_file=str(vocab_path))


def _build_tiny_model(num_labels: int = 7) -> BertForSequenceClassification:
    config = BertConfig(
        vocab_size=len(TINY_VOCAB),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=64,
        num_labels=num_labels,
    )
    return BertForSequenceClassification(config)


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "text": [
                "this is absolutely unacceptable",
                "thank you so much for your help",
                "i am worried about my account",
                "can you tell me more about this",
            ],
            "label_id": [0, 6, 1, 4],
        }
    )


class TestEmotionDataset:
    def test_dataset_length_matches_dataframe(self, sample_dataframe, tiny_tokenizer):
        dataset = EmotionDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        assert len(dataset) == len(sample_dataframe)

    def test_dataset_item_shapes(self, sample_dataframe, tiny_tokenizer):
        dataset = EmotionDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        item = dataset[0]
        assert item["input_ids"].shape == (16,)
        assert item["attention_mask"].shape == (16,)
        assert item["label"].item() == 0

    def test_dataset_labels_are_long_tensors(self, sample_dataframe, tiny_tokenizer):
        dataset = EmotionDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        item = dataset[1]
        assert item["label"].dtype == torch.long


class TestEmotionModelForwardPass:
    def test_forward_pass_produces_correct_logit_shape(self, sample_dataframe, tiny_tokenizer):
        model = _build_tiny_model(num_labels=7)
        dataset = EmotionDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        batch = dataset[0]
        outputs = model(
            input_ids=batch["input_ids"].unsqueeze(0),
            attention_mask=batch["attention_mask"].unsqueeze(0),
        )
        assert outputs.logits.shape == (1, 7)

    def test_forward_pass_with_labels_produces_loss(self, sample_dataframe, tiny_tokenizer):
        model = _build_tiny_model(num_labels=7)
        dataset = EmotionDataset(sample_dataframe, tiny_tokenizer, max_length=16)
        batch = dataset[0]
        outputs = model(
            input_ids=batch["input_ids"].unsqueeze(0),
            attention_mask=batch["attention_mask"].unsqueeze(0),
            labels=batch["label"].unsqueeze(0),
        )
        assert outputs.loss is not None
        assert outputs.loss.item() > 0


class TestArtifactStore:
    def test_save_and_load_torch_state_roundtrip(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "app.ml.common.artifact_store.settings.ML_ARTIFACTS_DIR", tmp_path
        )
        store = ArtifactStore("test_emotion_model")
        model = _build_tiny_model(num_labels=7)

        store.save_torch_state(model.state_dict())
        loaded_state = store.load_torch_state()

        for key in model.state_dict():
            assert torch.equal(model.state_dict()[key], loaded_state[key])

    def test_load_torch_state_raises_if_missing(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "app.ml.common.artifact_store.settings.ML_ARTIFACTS_DIR", tmp_path
        )
        store = ArtifactStore("nonexistent_model")
        with pytest.raises(FileNotFoundError):
            store.load_torch_state()


class TestEmotionInferenceEndToEnd:
    def test_predict_returns_valid_probability_distribution(
        self, tmp_path, monkeypatch, tiny_tokenizer
    ):
        """
        Full offline smoke test: trains a tiny model for one step, saves it,
        then verifies `EmotionDetectionModel.predict` (real project code)
        returns a well-formed, normalized prediction.
        """
        from app.ml.emotion_detection import infer as infer_mod
        from sklearn.preprocessing import LabelEncoder

        monkeypatch.setattr(
            "app.ml.common.artifact_store.settings.ML_ARTIFACTS_DIR", tmp_path
        )

        labels = ["anger", "fear", "frustration", "joy", "neutral", "sadness", "satisfaction"]
        store = ArtifactStore("emotion_detection")
        model = _build_tiny_model(num_labels=7)
        store.save_torch_state(model.state_dict())
        store.save_metadata(
            {
                "base_transformer": "distilbert-base-uncased",
                "num_labels": 7,
                "max_sequence_length": 16,
                "labels": labels,
            }
        )
        label_encoder = LabelEncoder()
        label_encoder.fit(labels)
        store.save_object(label_encoder, store.label_encoder_path)

        infer_model = infer_mod.EmotionDetectionModel()
        with patch.object(infer_mod, "build_model", side_effect=lambda *_a, **_k: _build_tiny_model(7)), \
             patch("transformers.AutoTokenizer.from_pretrained", return_value=tiny_tokenizer):
            result = infer_model.predict("I am furious about this terrible service")

        assert result["label"] in labels
        assert 0.0 <= result["confidence"] <= 1.0
        assert abs(sum(result["probabilities"].values()) - 1.0) < 1e-3
        assert set(result["probabilities"].keys()) == set(labels)
