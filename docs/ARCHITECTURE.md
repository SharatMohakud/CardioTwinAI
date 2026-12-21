# CardioTwin AI - Architecture

> Research and educational prototype. Not a medical diagnostic system.

## Layers

```mermaid
flowchart TB
    UI[Streamlit dashboard<br/>9 pages] -->|HTTP / JSON| API[FastAPI backend]
    API --> ROUTER[Central Routing Agent<br/>LangGraph StateGraph]
    API --> DB[(PostgreSQL)]

    ROUTER --> RISK[Cardiac Risk Agent<br/>sklearn / XGBoost]
    ROUTER --> ECG[ECG Analysis Agent<br/>SciPy + PyTorch 1D CNN]
    ROUTER --> TWIN[Digital Twin Agent<br/>state + what-if simulator]
    ROUTER --> MON[Health Monitoring Agent<br/>rules + trends]
    TWIN --> RISK

    RISK --> AGG[Response Aggregator]
    ECG --> AGG
    TWIN --> AGG
    MON --> AGG
    AGG --> API

    DE[Data engineering pipelines] --> DB
    DE --> FILES[(ECG files<br/>data/processed/ecg)]
    ECG --> FILES
    ROUTER -.logs.-> DB
```

## Components

| Component | Folder | Phase | Responsibility |
| --- | --- | --- | --- |
| Config + logging | `config/` | 1 | Settings from `.env`, shared logging |
| Data engineering | `data_engineering/`, `scripts/` | 2-3 | Download, validate, clean, features, load to DB |
| Database | `database/` | 2, 8 | SQLAlchemy models, Alembic migrations, sessions |
| Risk models | `models/cardiac_risk/`, `agents/risk_agent/` | 4 | Train/compare LR, RF, GB, XGBoost; `predict_risk()` |
| ECG models | `models/ecg/`, `agents/ecg_agent/` | 5 | Filtering, R-peaks, HRV, 1D CNN; `analyze_ecg()` |
| Digital twin | `digital_twin/`, `agents/digital_twin_agent/` | 6 | Baseline state, history, what-if scenarios |
| Monitoring | `agents/monitoring_agent/` | 7 | Threshold rules, baseline change, trends, stale data |
| Routing | `agents/routing_agent/` | 7 | Intent detection, LangGraph routing, failure handling |
| Aggregator | `agents/response_aggregator/` | 7 | Validate, label source, combine, explain |
| API | `api/` | 8 | REST endpoints, schemas, auth, errors |
| Dashboard | `dashboard/` | 9 | Streamlit + Plotly UI, talks only to the API |

## Key design decisions (Phase 1)

1. **Separate dataset pipelines.** Clinical (UCI Heart Disease) and ECG (PTB-XL) datasets do not share patients, so they are processed separately and linked only at the application level.
2. **ECG signals in files, metadata in PostgreSQL.** Avoids storing large arrays in relational columns.
3. **Agents are plain typed functions wrapped by LangGraph nodes.** Each can be tested without the graph.
4. **Rule-based intent routing first.** The system works without an LLM key; an LLM is an optional, configurable add-on.
5. **Dashboard calls only the API.** Keeps UI and business logic separate and testable.
6. **Dependencies added per phase.** Phase 1 installs only the core, so setup is fast and failures are easy to locate.
7. **Every value carries a source label**: measured, predicted or simulated.

## Folder structure

```
CardioTwinAI/
  agents/            routing_agent, risk_agent, ecg_agent, digital_twin_agent, monitoring_agent, response_aggregator
  api/               FastAPI app (Phase 8)
  config/            settings.py, logging_config.py
  dashboard/         Streamlit app (Phase 9)
  data/              raw/, processed/, external/  (git-ignored contents)
  data_engineering/  loaders, validation, features (Phase 2-3)
  database/          SQLAlchemy models, migrations (Phase 2)
  digital_twin/      state + simulator (Phase 6)
  docs/              architecture, progress log, later: datasets, DB, models, API
  logs/              runtime logs (git-ignored)
  models/            cardiac_risk/, ecg/ (code + git-ignored artifacts)
  notebooks/         EDA notebooks (Phase 3)
  scripts/           helper scripts
  tests/             pytest suite
```
