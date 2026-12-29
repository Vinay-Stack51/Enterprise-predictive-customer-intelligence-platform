# Enterprise Predictive Customer Intelligence Platform

An end-to-end AI-powered customer intelligence platform that ingests customer support
recordings or conversation transcripts, runs speech-to-text (OpenAI Whisper), NLP
classification (sentiment, emotion, intent, complaint category), extractive
summarization, pain-point extraction, behavioral customer segmentation (K-Means),
explainable churn-risk prediction (Low / Medium / High), LSTM complaint volume
forecasting, and actionable business insights — delivered through a FastAPI REST
backend and an interactive **Plotly + Streamlit** enterprise dashboard (plus the
existing React/Vite frontend).

## Contents

- [Features](#features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Folder Structure](#folder-structure)
- [Prerequisites](#prerequisites)
- [Environment Configuration](#environment-configuration)
- [Database Setup (PostgreSQL Primary / SQLite Local Fallback)](#database-setup)
- [Running the Application on Windows](#running-the-application-on-windows)
- [Running with Docker](#running-with-docker)
- [Synthetic Demonstration Data](#synthetic-demonstration-data)
- [Product Analytics Module](#product-analytics-module)
- [API Documentation](#api-documentation)
- [ML & NLP Models](#ml--nlp-models)
- [Testing Instructions](#testing-instructions)
- [Security Notes](#security-notes)
- [Known Limitations](#known-limitations)

---

## Features

1. **AI-Powered Conversation Analysis**
   - Validated audio upload (`.wav`, `.mp3`, `.flac`, `.m4a`, `.ogg`, `.webm`, max 25 MB, WAV header check, path-traversal protection)
   - Speech-to-text via **OpenAI Whisper** (`openai/whisper-base` Hugging Face pipeline, with optional `OPENAI_API_KEY` Whisper API fallback)
   - Direct text transcript submission as an alternative workflow
   - **Sentiment analysis** (`Positive`, `Neutral`, `Negative` + score in `[-1, +1]`)
   - **Emotion detection** (7 classes: anger, frustration, sadness, fear, neutral, satisfaction, joy)
   - **Intent classification** (8 classes: billing inquiry, technical support, cancellation, refund, account access, general inquiry, feature request, complaint)
   - **Concise extractive summarization** (grounded strictly in transcript text — no hallucinated content)
   - **Customer pain points & recurring complaint extraction**
   - Grounded template-based agent response drafts

2. **Customer Intelligence & Behavioral Segmentation**
   - Full Customer CRUD with duplicate email prevention (`409 Conflict`)
   - Customer intelligence profile with complete interaction history
   - Standardized **K-Means behavioral clustering** across interaction frequency, engagement score, sentiment, complaints, escalations, and lifetime value (transparent rule-based fallback when fewer than 4 customers exist)
   - Identification of **frequently interacting customers** and **negative interaction trends**

3. **Predictive Customer Churn Analysis**
   - Trained PyTorch MLP churn model (`ml_artifacts/churn_prediction/`) with automatic **transparent weighted baseline risk-scoring fallback** if artifacts are unavailable
   - **Low / Medium / High** risk classification with filter controls
   - Per-customer **contributing risk factors** and plain-English explanations
   - Displays real holdout test validation metrics loaded from `metrics.json`

4. **Enterprise Analytics Dashboard (8 Navigation Sections)**
   - `Overview Dashboard` — KPIs (total customers, conversations, interactions, positive/negative/neutral sentiment %, average engagement, high-risk count) + interactive Plotly charts with date, customer, sentiment, and risk filters
   - `Customers` — directory search/filter, add customer, intelligence profile, update/delete
   - `Conversation Analysis` — text analysis, audio upload + Whisper STT, processed history explorer
   - `Customer Segmentation` — criteria explanation, cluster table, scatter map, frequent & negative-trend tables
   - `Churn Prediction` — risk distribution, validation metrics, filterable register, per-customer risk factors
   - `Business Insights` — recurring complaints, pain points, sentiment shifts, actionable recommendations (with honest insufficient-data guard)
   - `Analytics` — deep-dive trends, 7-day PyTorch LSTM complaint forecast, CSV export
   - `Settings` — DB status, ML model health & metrics, STT config status, Load/Clear synthetic demo dataset

---

## System Architecture

```text
┌────────────────────────────────────────────────────────────────┐
│  Interactive Frontend (Plotly + Streamlit on :8501)            │
│  [Optional React + Vite SPA in frontend/ on :5173]             │
└───────────────────────────────┬────────────────────────────────┘
                                │ REST API (JSON + JWT Bearer)
                                ▼
┌────────────────────────────────────────────────────────────────┐
│  FastAPI Backend (:8000)                                       │
│  ├── api/v1/endpoints/  (auth, customers, calls, transcripts,  │
│  │                       pipeline, predictions, dashboard,     │
│  │                       intelligence)                         │
│  ├── services/          (PipelineService, AnalyticsService,    │
│  │                       NLPInsightsService, TranscriptService)│
│  ├── repositories/      (SQLAlchemy data access layer)         │
│  ├── models/            (ORM models w/ portable UUID/JSONB)    │
│  └── ml/                (Whisper STT, NLP baselines/DistilBERT,│
│                          PyTorch MLP/LSTM predictors)          │
└───────────────────────────────┬────────────────────────────────┘
                                │ SQLAlchemy ORM + Alembic
                                ▼
┌────────────────────────────────────────────────────────────────┐
│  PostgreSQL 16 (Primary)  |  SQLite (Optional Local Fallback)  │
└────────────────────────────────────────────────────────────────┘
```

---

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11+, FastAPI, Pydantic v2, Uvicorn |
| Database | PostgreSQL 16 (SQLAlchemy 2.0, Alembic migrations) + optional SQLite local fallback |
| AI / ML | PyTorch, scikit-learn, Transformers (DistilBERT + OpenAI Whisper), Joblib |
| Analytics | Pandas, NumPy |
| Visualizations | Plotly |
| Frontend | Streamlit + Plotly (`streamlit_app/`) and React + Vite (`frontend/`) |
| Auth & Security | bcrypt password hashing, PyJWT (`HS256`) access & refresh tokens, RBAC |

---

## Folder Structure

```text
enterprise-cx-intelligence-platform/
├── backend/
│   ├── alembic/                      # Database migrations (PostgreSQL)
│   ├── app/
│   │   ├── api/v1/endpoints/         # REST API routers (incl. intelligence.py)
│   │   ├── core/                     # config, constants, security, exceptions, logging
│   │   ├── db/                       # base (GUID/JSONType), session, init_db, seed_demo
│   │   ├── ml/                       # 9 ML models + Whisper STT + NLP baseline trainer
│   │   ├── models/                   # SQLAlchemy ORM models
│   │   ├── repositories/             # Repository layer
│   │   ├── schemas/                  # Pydantic schemas
│   │   └── services/                 # Pipeline, Analytics, NLP Insights, Transcript
│   └── requirements.txt
├── streamlit_app/                    # Enterprise Plotly + Streamlit UI (8 sections)
│   ├── app.py
│   ├── api_client.py
│   └── charts.py
├── frontend/                         # Existing React + Vite frontend
├── datasets/                         # Training datasets & generators
├── ml_artifacts/                     # Trained model weights, pipelines, metrics.json
├── tests/
│   ├── ml/                           # 87 ML unit & pipeline tests
│   └── backend/                      # Postgres tests + self-contained E2E suite
├── start_backend.ps1                 # Windows backend launcher
├── start_frontend.ps1                # Windows Streamlit frontend launcher
├── docker-compose.yml
└── .env.example
```

---

## Prerequisites

- **Python 3.11+** (tested on Python 3.11.9 on Windows)
- **PostgreSQL 16** (recommended for production; optional for local demo using `-UseSqliteDemo`)
- **ffmpeg** (optional; required only for non-WAV audio formats such as `.mp3`, `.m4a`, `.webm` when running local Whisper)
- **Node.js 20+** (optional; required only if running the legacy React frontend in `frontend/`)

---

## Environment Configuration

Copy `.env.example` to `.env` and configure values:

```powershell
Copy-Item .env.example .env
```

Key variables (never commit real secrets):

| Variable | Purpose |
|---|---|
| `SECRET_KEY` | JWT signing secret — generate a strong random value for production |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB` | PostgreSQL connection settings |
| `USE_SQLITE_FALLBACK` | Set `true` only for local demos/testing when PostgreSQL is unavailable |
| `OPENAI_API_KEY` | Optional OpenAI API key for cloud Whisper (`whisper-1`) fallback |
| `STT_MODEL_NAME` | Local Hugging Face Whisper checkpoint (default `openai/whisper-base`) |
| `MAX_AUDIO_UPLOAD_MB` | Upload size limit in MB (default `25`) |
| `CORS_ORIGINS` | JSON array of allowed frontend origins |
| `API_BASE_URL` | FastAPI base URL used by Streamlit frontend (default `http://localhost:8000/api/v1`) |

---

## Database Setup

### PostgreSQL (Primary / Production)

```powershell
# Create database and apply Alembic migrations
createdb -U postgres cx_platform_db
cd backend
alembic upgrade head
```

### Local SQLite Fallback (When PostgreSQL is Not Installed)

Use `-UseSqliteDemo` with `start_backend.ps1` (or set `USE_SQLITE_FALLBACK=true`). Tables are created automatically at startup in `data/cx_platform.db` with foreign keys enabled and full persistence across restarts.

---

## Running the Application on Windows

### 1. Install Dependencies

```powershell
cd backend
pip install -r requirements.txt
# Ensure PyJWT, soundfile, and numpy-compatible scipy are present:
pip install PyJWT soundfile "scipy>=1.14.0"
```

### 2. Train NLP Baseline Classifiers (Emotion, Intent, Complaint)

```powershell
cd backend
python -m app.ml.train_nlp_baselines
```

### 3. Start Backend (Terminal 1)

```powershell
# With PostgreSQL configured in .env:
.\start_backend.ps1

# OR without PostgreSQL (persistent local SQLite fallback):
.\start_backend.ps1 -UseSqliteDemo
```

Swagger UI: `http://localhost:8000/docs`  
Health Check: `http://localhost:8000/health`

### 4. Start Interactive Dashboard (Terminal 2)

```powershell
.\start_frontend.ps1
```

Dashboard UI: `http://localhost:8501`

**Default seeded admin credentials** (rotate immediately in production):
- Email: `admin@cx-platform.local`
- Password: `ChangeMe123!`

---

## Running with Docker

```powershell
Copy-Item .env.example .env   # edit SECRET_KEY and POSTGRES_PASSWORD
docker compose up --build
```

---

## Synthetic Demonstration Data

In the dashboard under **Settings → Synthetic Demonstration Dataset**, click **Load Sample Dataset** (Admin/Manager role).

- Inserts **20 realistic synthetic customers** (`@demo-cx.example`) and **analyzed conversations** across varied sentiments, intents, complaints, engagement levels, and churn-risk profiles.
- Every record is explicitly flagged (`is_sample_data: true` and `@demo-cx.example` email suffix), and the UI displays a clear banner when sample data is present.
- All dashboard KPIs, charts, segments, churn scores, and insights are computed directly from those stored database records through the real NLP/ML pipeline.
- Loading is idempotent; clicking **Clear Sample Dataset** removes only synthetic records and leaves real customer data untouched.

---

## Product Analytics Module

Alongside Customer Intelligence (which analyzes the business's *customers* and their
conversations), the platform includes a **logically separate Product Analytics module**
that measures how *application users* interact with the software itself.

### Database Schema (Migration `0002_product_analytics.py`)

Five dedicated tables (preserving PostgreSQL native `UUID`/`JSONB` and SQLite fallback compatibility):

| Table | Purpose |
|---|---|
| `product_users` | Tracked software users (`external_user_key`, optional FK `auth_user_id -> users.id`, `registered_at`, `first_seen_at`, `last_seen_at`, `is_sample_data`) |
| `product_sessions` | User sessions (`session_key`, `started_at`, `ended_at`, `duration_seconds`, `status`: `active`/`completed`/`abandoned`, `event_count`) |
| `product_events` | Granular events (`event_name`, `feature_name`, `workflow_name`, `occurred_at`, `event_metadata`) |
| `product_feature_usage` | Normalized per-user, per-feature aggregate (`UNIQUE(product_user_id, feature_name)`, `usage_count`) |
| `product_feedback` | In-app feedback (`feature_name`, `category`, `rating` 1–5, `sentiment`, `comment`) |

Apply migrations on PostgreSQL:

```powershell
cd backend
alembic upgrade head      # applies 0001 -> 0002
alembic downgrade 0001    # rolls back Product Analytics tables cleanly
```

*(When using `-UseSqliteDemo`, tables are created automatically at startup without modifying existing Customer Intelligence records.)*

### Analytics Capabilities & Metric Methodology

- **DAU / WAU / MAU**: Distinct `product_user_id` counts over 1 calendar day (DAU), 7 days (WAU), and 30 days (MAU) ending on the reference date — no double-counting.
- **Day-N Retention (D1 / D7 / D30)**: Classic cohort-eligible retention — among users registered at least *N* days before the reference date, the percentage active on exact Day *N*. Weekly cohort heatmap groups users by ISO Monday registration week (`W0`–`W6`).
- **Feature Adoption**: `unique_users_using_feature / total_registered_users × 100`. Lifecycle/meta events (`login`, `logout`, `session_*`, `feedback_submitted`, `website_visit`, `registration_*`) are excluded from feature adoption counts.
- **Funnel Analysis**: Strict sequential progression per user ordered by timestamp for Registration (`website_visit → registration_started → registration_completed → first_login → first_feature_used`), Conversation Analysis Workflow, or custom event sequences.
- **Session Analytics**: Completion rate (`completed / (completed + abandoned)`), average duration, sessions per user, top features used per session, and Day × Hour (UTC) activity heatmap.
- **Product Feedback & Insights**: Rating-based sentiment (`4–5` Positive, `3` Neutral, `1–2` Negative), category/feature complaint breakdowns, and data-backed UX recommendations with honest insufficient-data guards (`< 3` users or `< 10` events).

### Product Analytics REST Endpoints (`/api/v1/product-analytics/*`)

- `POST /events` & `POST /events/batch` — track single or batched events
- `GET /events` — raw event log viewer (date, feature, event filters)
- `POST /sessions/start` & `POST /sessions/{session_key}/end` — session lifecycle & duration tracking
- `POST /feedback` & `GET /feedback` — submit & analyze product feedback
- `GET /overview`, `/retention`, `/features`, `/sessions`, `/insights`
- `GET /funnels` & `POST /funnels/custom`
- `POST /demo/load` & `DELETE /demo/clear` *(Admin/Manager only; affects only `is_sample_data = true` records)*

### Product Analytics Demo Data

In the Streamlit UI, switch the sidebar **Workspace Module** to **Product Analytics** and click **Load PA Demo Data** (Admin/Manager role). This idempotently loads 45 synthetic app users (`is_sample_data = true`, `@pa-demo.example`), sessions, events, and feedback without touching Customer Intelligence or genuine user records.

---

## API Documentation

Interactive OpenAPI docs are served live at `http://localhost:8000/docs` and `/redoc`.

Key endpoint groups:
- `POST /api/v1/auth/register`, `/login`, `/refresh`, `GET /me`
- `GET/POST/PATCH/DELETE /api/v1/customers`
- `GET/POST/PATCH/DELETE /api/v1/calls`
- `POST /api/v1/calls/{call_id}/transcribe` (validated audio upload + Whisper STT)
- `POST /api/v1/calls/{call_id}/transcript` (direct text transcript submission)
- `POST /api/v1/calls/{call_id}/process` (full AI pipeline)
- `GET /api/v1/calls/{call_id}/response` (grounded response draft)
- `GET /api/v1/intelligence/dashboard` (KPIs + 8 chart series with filters)
- `GET /api/v1/intelligence/conversations` & `POST /api/v1/intelligence/conversations/analyze`
- `GET /api/v1/intelligence/segmentation` (K-Means + explanations)
- `GET /api/v1/intelligence/churn` (Low/Medium/High + risk factors + validation metrics)
- `GET /api/v1/intelligence/customers/{customer_id}/profile`
- `GET /api/v1/intelligence/insights` (data-backed insights & recommendations)
- `GET /api/v1/intelligence/system-status`
- `POST /api/v1/intelligence/demo/load` & `DELETE /api/v1/intelligence/demo/clear`
- `GET /api/v1/dashboard/manager/*` (trends, escalations, CSAT, churn, LSTM forecast)

---

## ML & NLP Models

| Model | Artifact Type | Real Holdout Metrics (from `metrics.json`) |
|---|---|---|
| `emotion_detection` | TF-IDF + LogisticRegression (DistilBERT supported) | Accuracy `1.0000`, F1 `1.0000` *(template-based synthetic split)* |
| `intent_classification` | TF-IDF + LogisticRegression (DistilBERT supported) | Accuracy `1.0000`, F1 `1.0000` *(template-based synthetic split)* |
| `complaint_classification` | TF-IDF + LogisticRegression (DistilBERT supported) | Accuracy `1.0000`, F1 `1.0000` *(template-based synthetic split)* |
| `churn_prediction` | PyTorch Tabular MLP | Accuracy `0.7433`, F1 `0.6563`, ROC-AUC `0.8140` |
| `escalation_prediction` | PyTorch Tabular MLP | Accuracy `0.6867`, F1 `0.6835`, ROC-AUC `0.7519` |
| `severity_prediction` | PyTorch Tabular MLP | Accuracy `0.5433`, F1 `0.5408` |
| `resolution_time_prediction` | PyTorch Tabular MLP Regressor | MAE `3.21 min`, R² `0.9507` |
| `satisfaction_prediction` | PyTorch Tabular MLP Regressor | MAE `0.27`, R² `0.8197` |
| `complaint_volume_forecasting` | PyTorch LSTM | MAE `8.14`, R² `0.6920` |

*Note: The 1.0000 scores on the three text-classification NLP baselines reflect the structured template-based synthetic CSV splits shipped in `datasets/`. Real-world free-text accuracy should be evaluated on real annotated customer transcripts.*

---

## Testing Instructions

```powershell
# 1. ML unit & pipeline tests (87 tests)
cd backend
$env:PYTHONPATH="."
pytest ../tests/ml/ -v

# 2. Self-contained end-to-end backend & Product Analytics tests (SQLite isolated DB)
$env:PYTHONPATH="."
$env:USE_SQLITE_FALLBACK="true"
pytest ../tests/backend/test_intelligence_e2e.py ../tests/backend/test_product_analytics.py -v --noconftest

# 3. Full PostgreSQL backend tests (requires running PostgreSQL instance)
createdb -U postgres cx_platform_test
$env:POSTGRES_DB="cx_platform_test"
alembic upgrade head
pytest ../tests/backend/ -v
```

### Latest Verified Test Results

- `tests/ml/` (all 9 ML model pipelines + STT/response generation): **87 passed** (35.09s)
- `tests/backend/test_product_analytics.py` (exact-math DAU/WAU/MAU, D1/D7/D30 retention, cohorts, feature adoption, funnel conversion/drop-off, sessions, feedback, validation, demo isolation): **2 passed** (34.54s)
- `tests/backend/test_intelligence_e2e.py` (auth, `/auth/me`, CRUD, duplicate prevention, audio validation, full AI pipeline, insights guard, demo idempotency, KPI parity): **5 passed** (in combined 7-test run)
- Alembic offline SQL validation: `0001 -> 0002` upgrade and `0002 -> 0001` downgrade SQL generated cleanly
- Live stack verification: **52 OpenAPI routes** (`14` Product Analytics), `401`/`403`/`404`/`422` error checks passed, **11/11** Product Analytics Plotly charts verified, **9/9** ML models ready

---

## Security Notes

- Passwords are hashed with **bcrypt** (12 rounds); never stored or returned in plaintext.
- JWT access/refresh tokens enforce token `type` claims and expiration.
- Secrets (`SECRET_KEY`, DB credentials, `OPENAI_API_KEY`) are loaded strictly from environment variables.
- Audio uploads enforce extension allowlists, non-empty checks, size limits, WAV header validation, and safe path resolution.
- Unhandled exceptions return generic `500` JSON messages without exposing internal stack traces or secrets.

---

## Known Limitations

- **PostgreSQL & Node.js**: Running the legacy React frontend (`frontend/`) requires Node.js 20+; running against live PostgreSQL requires a PostgreSQL 16 server (or Docker). The platform runs end-to-end locally on Windows using the Plotly + Streamlit frontend and SQLite fallback when those are not installed.
- **Whisper STT**: First-run local transcription requires downloading `openai/whisper-base` from Hugging Face (or configuring `OPENAI_API_KEY`). Non-WAV formats require `ffmpeg`.
- **Churn feature defaults**: `contract_type` and `payment_delay_count` are not tracked in the current schema and default to `"monthly"` and `0`.
- **NLP training data**: The three text-classification datasets are template-generated synthetic CSVs; fine-tuning DistilBERT on real customer transcripts is recommended for production deployment.
