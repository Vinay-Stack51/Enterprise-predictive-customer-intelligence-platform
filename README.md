# Enterprise Predictive Customer Intelligence Platform

A production-grade AI platform that listens to customer support calls, transcribes them,
understands customer intent and emotion, predicts churn/escalation/satisfaction/resolution
time, classifies and forecasts complaints, drafts grounded agent responses, and surfaces
everything through an Agent Assist dashboard and a Manager analytics dashboard.

## Contents

- [Architecture Overview](#architecture-overview)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Development Setup](#local-development-setup)
- [Running with Docker](#running-with-docker)
- [Training the ML Models](#training-the-ml-models)
- [Running Tests](#running-tests)
- [Environment Variables](#environment-variables)
- [API Overview](#api-overview)
- [Known Limitations](#known-limitations)
- [Further Documentation](#further-documentation)

## Architecture Overview

The platform is a **modular monolith**: one FastAPI application with clean internal
boundaries (`api/` → `services/` → `repositories/` → `models/`), plus a self-contained
`ml/` package holding nine independently trainable models and a template-based response
generator. A `PipelineService` orchestrates the ML models with plain Python control flow —
no LangChain/CrewAI — making the pipeline easy to read, debug, and test end-to-end.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full system design rationale and
[`docs/MODELS.md`](docs/MODELS.md) for per-model details and real achieved metrics.

## Tech Stack

| Layer | Technology |
|---|---|
| Backend API | Python, FastAPI |
| ML | PyTorch, Hugging Face Transformers, scikit-learn |
| Database | PostgreSQL (SQLAlchemy ORM, Alembic migrations) |
| Frontend | React, Vite, recharts |
| Deployment | Docker, Docker Compose |

## Project Structure

```
enterprise-cx-intelligence-platform/
├── docker-compose.yml
├── .env.example
├── backend/
│   ├── app/
│   │   ├── main.py                 # FastAPI entrypoint
│   │   ├── core/                   # config, security, logging, exceptions
│   │   ├── db/                     # SQLAlchemy engine/session/base
│   │   ├── models/                 # ORM models
│   │   ├── schemas/                # Pydantic request/response schemas
│   │   ├── repositories/           # DB access layer
│   │   ├── api/v1/endpoints/       # FastAPI routers
│   │   ├── services/               # business logic + pipeline orchestration
│   │   └── ml/                     # 9 ML models + response generation
│   ├── alembic/                    # DB migrations
│   └── requirements.txt
├── frontend/
│   └── src/                        # React app (Agent Assist + Manager dashboards)
├── datasets/                       # per-model training data (generators + raw + processed)
├── ml_artifacts/                   # trained model weights, preprocessors, metrics (generated)
├── tests/
│   ├── ml/                         # per-model ML pipeline tests
│   └── backend/                    # API + pipeline integration tests
└── docs/
    ├── ARCHITECTURE.md
    └── MODELS.md
```

## Local Development Setup

### Prerequisites
- Python 3.12+
- Node.js 20+
- PostgreSQL 16 (local install or via Docker)

### Backend

```bash
cd backend
pip install -r requirements.txt
cp ../.env.example .env   # edit POSTGRES_* and SECRET_KEY

# Start Postgres locally (or via Docker — see below), then:
alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger API documentation.

### Frontend

```bash
cd frontend
npm install
cp .env.example .env
npm run dev
```

Visit `http://localhost:5173`. The Vite dev server proxies `/api` to `http://localhost:8000`.

## Running with Docker

```bash
cp .env.example .env   # edit SECRET_KEY and POSTGRES_PASSWORD before any real deployment
docker compose up --build
```

- Backend: `http://localhost:8000/docs`
- Frontend: `http://localhost:80`

The backend container waits for Postgres to accept connections, runs Alembic migrations
automatically, then starts Uvicorn (see `backend/docker-entrypoint.sh`). Trained model
artifacts under `ml_artifacts/` and datasets under `datasets/` are bind-mounted from the
host, not baked into the image — train models locally first (see below), or mount a
volume that already contains them.

## Training the ML Models

Each of the 9 models follows the same lifecycle. Example for emotion detection:

```bash
cd backend
python -m app.ml.emotion_detection.preprocess   # generates train/val/test splits
python -m app.ml.emotion_detection.train        # trains and checkpoints the best model
python -m app.ml.emotion_detection.evaluate      # reports test-set metrics
```

Replace `emotion_detection` with any of: `intent_classification`,
`complaint_classification`, `escalation_prediction`, `churn_prediction`,
`resolution_time_prediction`, `satisfaction_prediction`,
`complaint_volume_forecasting`, `severity_prediction`.

Each model's synthetic training dataset can be regenerated via its generator script, e.g.:

```bash
cd datasets/emotion_detection
python generate_dataset.py --rows-per-class 400
```

See [`docs/MODELS.md`](docs/MODELS.md) for each model's architecture, dataset schema, and
real metrics achieved during training in this environment.

## Running Tests

```bash
# ML pipeline tests (dataset/model/inference logic — no live DB required)
cd backend
PYTHONPATH=. pytest ../tests/ml/ -v

# Backend API + pipeline integration tests (require a real Postgres test DB —
# the schema uses native Postgres ENUM/JSONB types that don't compile
# against SQLite, so a real Postgres instance is required, not a substitute)
createdb -U postgres cx_platform_test
POSTGRES_DB=cx_platform_test alembic upgrade head
cd ..
POSTGRES_USER=postgres POSTGRES_PASSWORD=postgres POSTGRES_HOST=localhost \
  POSTGRES_DB=cx_platform_test PYTHONPATH=backend pytest tests/ -v
```

All 128 tests (87 ML + 41 backend) pass as of the last verified run.

## Environment Variables

See `.env.example` for the full list with defaults. Key variables:

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | JWT signing secret — **must** be changed for production |
| `POSTGRES_*` | Database connection settings |
| `ML_ARTIFACTS_DIR` / `DATASETS_DIR` | Paths for trained models / training data (absolute paths required in Docker; see `docs/ARCHITECTURE.md`) |
| `STT_MODEL_NAME` | Hugging Face Whisper checkpoint used for transcription |
| `CORS_ORIGINS` | Allowed frontend origins |

## API Overview

The full interactive API reference is served at `/docs` (Swagger UI) and `/redoc` once the
backend is running. High-level endpoint groups:

- `POST /api/v1/auth/*` — registration, login, token refresh
- `/api/v1/customers`, `/api/v1/agents`, `/api/v1/calls` — core CRUD
- `POST /api/v1/calls/{id}/transcribe` — upload call audio, get a transcript
- `POST /api/v1/calls/{id}/process` — run the full ML pipeline on a call
- `GET /api/v1/calls/{id}/response` — retrieve the AI-drafted response
- `/api/v1/predictions/*` — read persisted ML predictions
- `/api/v1/dashboard/manager/*` — complaint trend, escalation, satisfaction, churn, forecast
- `/api/v1/dashboard/agent/{id}/performance` — per-agent performance summary

## Known Limitations

- **Hugging Face Hub access**: the three transformer-based models (emotion, intent,
  complaint classification) require downloading pretrained weights (`distilbert-base-uncased`)
  and the Whisper STT checkpoint from the Hugging Face Hub at first run. This was not
  reachable from the sandboxed development environment used to build this project, so
  those three models were validated architecturally (dataset/preprocessing/training-loop/
  evaluation/inference logic all confirmed correct via substituted tiny local models) but
  not fine-tuned to convergence in this environment. They will train normally in any
  environment with standard internet access.
- **Churn model feature gaps**: `contract_type` and `payment_delay_count` (churn model
  inputs) aren't tracked in the current schema; `DashboardService.churn_summary()` defaults
  them (`"monthly"`, `0`) with an explicit code comment rather than silently guessing. A
  production rollout would add these as real tracked columns.
- **No caching layer**: per the tech stack constraints (no Redis), manager dashboard
  aggregations are computed on-demand rather than cached/precomputed. Fine at this
  platform's scale; would move to scheduled `DashboardSnapshot` precomputation at larger scale.
- **Response generation is template-based, not generative**: per the tech stack constraints
  (no LangChain/CrewAI, no external generative APIs), customer-facing response drafts are
  produced by a deterministic template engine grounded in ML predictions, not a language
  model. See `docs/ARCHITECTURE.md` for the rationale.

## Further Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — system design deep dive
- [`docs/MODELS.md`](docs/MODELS.md) — per-model architecture, dataset, and real metrics
- [`docs/PRODUCTION_REVIEW.md`](docs/PRODUCTION_REVIEW.md) — final production readiness
  review, requirements checklist, real bugs found and fixed during development, security
  and deployment checklists
