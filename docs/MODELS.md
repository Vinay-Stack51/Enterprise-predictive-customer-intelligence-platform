# ML Model Reference

Each model follows the same file layout: `config.yaml`, `dataset.py`, `preprocess.py`,
`model.py`, `train.py`, `evaluate.py`, `infer.py`. All nine implement the shared
`BaseInferenceModel` interface (`ml/common/base_model.py`) so `PipelineService` can invoke
them polymorphically.

**A note on metrics below**: the six tabular/time-series models were trained to real
convergence and evaluated end-to-end in this environment — the metrics quoted are real,
reproduced test-set results, not estimates. The three transformer-based text classifiers
require downloading `distilbert-base-uncased` from the Hugging Face Hub, which was not
reachable from this sandboxed development environment; their full pipelines (dataset
generation, preprocessing, training loop, checkpointing, evaluation, inference) were
verified correct using a substituted tiny local BERT config/tokenizer (see each model's
test file in `tests/ml/`), but real accuracy metrics against the actual DistilBERT backbone
would need to be produced in an environment with standard internet access.

---

## 1. Emotion Detection

- **Location**: `app/ml/emotion_detection/`
- **Architecture**: `AutoModelForSequenceClassification` (DistilBERT backbone), 7-way
  classification.
- **Classes**: `anger`, `frustration`, `sadness`, `fear`, `neutral`, `satisfaction`, `joy`.
- **Dataset**: 2,800-row synthetic templated customer-utterance corpus
  (`datasets/emotion_detection/generate_dataset.py`), deduplicated to ~1,589 unique rows.
- **Status**: Pipeline verified correct (train/eval/infer loops, checkpointing, label
  encoding all pass real integration tests). Real DistilBERT fine-tuning requires HF Hub access.

## 2. Intent Classification

- **Location**: `app/ml/intent_classification/`
- **Architecture**: `AutoModelForSequenceClassification` (DistilBERT backbone), 8-way
  classification.
- **Classes**: `billing_inquiry`, `technical_support`, `cancellation_request`,
  `refund_request`, `account_access`, `general_inquiry`, `feature_request`, `complaint`.
- **Dataset**: 3,200-row synthetic templated corpus, deduplicated to ~534 unique rows.
- **Status**: Same as Emotion Detection — pipeline verified, real fine-tuning pending HF access.

## 3. Complaint Classification

- **Location**: `app/ml/complaint_classification/`
- **Architecture**: `AutoModelForSequenceClassification` (DistilBERT backbone), 7-way
  classification.
- **Classes**: `billing_dispute`, `service_quality`, `product_defect`, `delivery_issue`,
  `staff_behavior`, `communication_failure`, `contract_terms`.
- **Dataset**: 2,800-row synthetic corpus, deduplicated to ~443 unique rows.
- **Status**: Same as above.

## 4. Escalation Prediction

- **Location**: `app/ml/escalation_prediction/`
- **Architecture**: Custom PyTorch MLP (`Linear→BatchNorm→ReLU→Dropout` × 2, hidden dims
  `[64, 32]`), binary classification via `BCEWithLogitsLoss`.
- **Features**: tenure, account tier, lifetime value, emotion intensity, sentiment score,
  complaint severity, call duration, prior escalation count, intent, agent seniority.
- **Dataset**: 6,000-row synthetic tabular dataset with logistic-noise labeling
  (51.1% positive rate).
- **Real achieved test metrics**: Accuracy **0.6867**, F1 **0.6835**, ROC-AUC **0.7519**.

## 5. Customer Churn Prediction

- **Location**: `app/ml/churn_prediction/`
- **Architecture**: Custom PyTorch MLP, identical shape to Escalation, binary classification.
- **Features**: tenure, account tier, lifetime value, complaint count (90d), avg
  satisfaction, escalation count (90d), support call frequency, days since last
  interaction, contract type, payment delay count.
- **Dataset**: 6,000-row synthetic tabular dataset (38.9% churn rate).
- **Real achieved test metrics**: Accuracy **0.7433**, F1 **0.6562**, ROC-AUC **0.8140**.

## 6. Resolution Time Prediction

- **Location**: `app/ml/resolution_time_prediction/`
- **Architecture**: Custom PyTorch MLP regressor (hidden dims `[64, 32]`), `MSELoss`
  against a standardized target, inverse-transformed to minutes at inference.
- **Features**: emotion intensity, agent seniority (months), prior interactions, issue
  complexity score, intent, complaint severity, account tier, channel.
- **Dataset**: 6,000-row synthetic dataset, average resolution time 45.3 minutes.
- **Real achieved test metrics**: MAE **3.21 min**, RMSE **4.08 min**, R² **0.9507**.

## 7. Customer Satisfaction Prediction

- **Location**: `app/ml/satisfaction_prediction/`
- **Architecture**: Custom PyTorch MLP regressor, predicting CSAT on a 1.0–5.0 scale.
- **Features**: emotion intensity, sentiment score, resolution time, escalation flag,
  agent seniority, prior interactions, intent, complaint severity, account tier — notably
  consuming outputs from the Escalation and Resolution Time models as inputs.
- **Dataset**: 6,000-row synthetic dataset, average CSAT 2.36 (std 0.85).
- **Real achieved test metrics**: MAE **0.272**, RMSE **0.344**, R² **0.8197**.

## 8. Complaint Volume Forecasting

- **Location**: `app/ml/complaint_volume_forecasting/`
- **Architecture**: Custom PyTorch LSTM (2 layers, hidden size 32) over a 14-day sliding
  window of `(scaled_complaint_count, sin(day_of_week), cos(day_of_week))`, predicting the
  next day's count. Supports iterative multi-day forecasting.
- **Dataset**: 1,095 days (~3 years) of synthetic daily complaint counts with trend, weekly
  seasonality, and injected multi-day "incident spike" events. **Time-ordered split**
  (not random) — 862 train / 109 val / 110 test windows.
- **Real achieved test metrics**: MAE **8.14 complaints/day**, RMSE **11.46**, R² **0.6920**
  (average daily volume ~50; injected random spikes are inherently hard to predict, which
  is reflected in the R²).

## 9. Issue Severity Prediction

- **Location**: `app/ml/severity_prediction/`
- **Architecture**: Custom PyTorch MLP, 4-way classification via `CrossEntropyLoss`.
- **Classes**: `low`, `medium`, `high`, `critical`.
- **Features**: emotion intensity, sentiment score, prior complaints/escalations count,
  keyword urgency score, complaint category, intent, account tier.
- **Dataset**: 6,000-row synthetic dataset — thresholds were recalibrated during
  development after an initial pass produced severe class imbalance (critical: 37/6000
  rows); recalibrated to distribution quantiles for a balanced ~1450–1560 rows per class.
- **Real achieved test metrics**: Accuracy **0.5433**, F1 **0.5408** (vs. 0.25 random-chance
  baseline for 4 balanced classes).

---

## Response Generation (not a trained model)

- **Location**: `app/ml/response_generation/`
- **Architecture**: Deterministic template engine (see `docs/ARCHITECTURE.md` for
  rationale) — templates keyed by `(intent, emotional tone, severity)`, filled with live
  prediction values. Implements `BaseInferenceModel` for interface consistency even though
  it has no trained weights.
- **Determinism**: variant selection uses `hashlib.sha256` (not Python's per-process
  randomized built-in `hash()`), so identical inputs always produce identical output —
  verified directly in `tests/ml/test_response_generation.py`.
