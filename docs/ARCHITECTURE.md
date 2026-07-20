# Architecture

## Design Philosophy

This platform is built as a **modular monolith** rather than a microservices
architecture. Given the explicit tech stack constraints (no Kubernetes, no Kafka, no
Redis), a single well-structured FastAPI application with clean internal module
boundaries is more appropriate than a distributed system — it's simpler to deploy, easier
to debug end-to-end, and every internal boundary (`api` → `services` → `repositories` →
`models`) is still independently testable.

## Request Flow

A typical call-processing flow through the system:

1. **Call creation** — `POST /calls` creates a `Call` row linked to a `Customer` and
   optionally an `Agent`.
2. **Transcription** — `POST /calls/{id}/transcribe` accepts an audio upload,
   `TranscriptService` persists the file and calls `SpeechToTextModel` (a pretrained
   Whisper checkpoint via Hugging Face `pipeline()`), storing the resulting `Transcript`.
3. **ML pipeline** — `POST /calls/{id}/process` invokes `PipelineService.run_pipeline()`,
   which runs, in order:
   - `EmotionDetectionModel` (transformer classifier)
   - `IntentClassificationModel` (transformer classifier)
   - `ComplaintClassificationModel` (transformer classifier, conditional on intent)
   - `SeverityPredictionModel` (tabular MLP, conditional on complaint category)
   - `EscalationPredictionModel` (tabular MLP)
   - `ResolutionTimePredictionModel` (tabular MLP regressor)
   - `SatisfactionPredictionModel` (tabular MLP regressor, consumes upstream outputs)
   - `ResponseGenerationModel` (deterministic template engine)

   Each result is persisted as a `Prediction` row (a single polymorphic table
   discriminated by `prediction_type`, with a JSONB `payload` column — this avoids nine
   near-identical tables while keeping the schema queryable). A `Complaint` row is created
   when applicable, and `Call.status` transitions to `ESCALATED` when predicted.
4. **Agent Assist** — the React frontend's `CallDetailPage` polls the transcript and
   predictions, rendering `AgentAssistPanel` with the emotion/intent/severity badges,
   key metrics, and the AI-suggested response.
5. **Manager Dashboard** — `DashboardService` aggregates across calls/complaints/
   predictions on-demand (no caching layer, per the tech stack constraint excluding
   Redis), including a live per-customer churn-risk ranking and a forward-looking
   complaint volume forecast from the LSTM model.

## Why Three Distinct ML Architecture Families

The nine models deliberately span three architecture families, matching the natural
structure of each prediction problem rather than forcing one architecture everywhere:

1. **Transformer text classifiers** (emotion, intent, complaint classification) —
   `AutoModelForSequenceClassification` fine-tuned per task. Natural fit for
   free-text classification.
2. **Tabular MLPs** (escalation, churn, resolution time, satisfaction, severity) — custom
   PyTorch feedforward networks over `ColumnTransformer`-engineered structured features.
   These problems are fundamentally about structured business/relationship signals
   (tenure, prior complaints, account tier), not free text — a transformer would be the
   wrong tool here.
3. **LSTM time-series model** (complaint volume forecasting) — the only genuinely
   sequential/temporal prediction problem, given a proper time-ordered train/val/test
   split and sliding-window sequence construction, rather than random/stratified
   splitting like the other models.

## Why Template-Based Response Generation

The response generation component (`ml/response_generation/`) is a deterministic template
engine, not a generative language model, for two reasons:

1. **Tech stack constraints** explicitly exclude LangChain/CrewAI and external generative
   APIs.
2. **Auditability and safety**: customer-facing text drafted by a rules-based system,
   grounded entirely in upstream ML predictions (intent, emotion, estimated resolution
   time, severity, escalation status), is fully predictable and reviewable — there's no
   hallucination risk. Template *selection* is deterministic (hash-seeded via `hashlib`,
   not Python's randomized-per-process built-in `hash()`) given identical inputs, so the
   same call context always produces the same draft, and `ResponseService` can cheaply
   regenerate it on demand from persisted predictions rather than storing the text
   redundantly.

## Database Design Notes

- **UUID primary keys** everywhere, generated client-side (`uuid.uuid4()`) rather than
  relying on DB sequence generation.
- **Native Postgres ENUM types** for all discrete/categorical columns
  (`user_role`, `call_status`, `prediction_type`, etc.) rather than plain strings —
  enforces valid states at the database level, not just the application level.
- A **critical SQLAlchemy gotcha** worth calling out explicitly: `sqlalchemy.Enum(SomeEnum)`
  binds parameters using the Python enum member's `.name` by default, not `.value`, unless
  `values_callable` is supplied. Since every Postgres ENUM type here was created with
  lowercase values matching each `.value`, this schema uses a shared `pg_enum()` helper
  (`db/base.py`) everywhere instead of raw `Enum(...)` — omitting it caused every DB query
  or insert touching an enum column to fail with `invalid input value for enum ...` in
  this project's own testing (see `docs/MODELS.md` is unrelated; this was caught in the
  backend integration test suite).
- **Single polymorphic `predictions` table** (see Request Flow above) instead of nine
  per-model tables — reduces schema sprawl while keeping a composite
  `(call_id, prediction_type)` index for fast lookups.

## Path Resolution Across Local Dev and Docker

`ML_ARTIFACTS_DIR` and `DATASETS_DIR` (in `core/config.py`) default to paths computed
relative to the project root (`Path(__file__).resolve().parents[3]`) for local
development, where `backend/` sits as a sibling of `ml_artifacts/` and `datasets/`.
Inside the Docker container, the backend `Dockerfile` copies `backend/`'s *contents*
directly into `/app`, changing the relative directory structure — so
`docker-compose.yml` explicitly overrides both variables to absolute container paths
(`/app/ml_artifacts`, `/app/datasets`) and bind-mounts the host directories there,
rather than relying on the local-dev default resolution logic inside the container.
