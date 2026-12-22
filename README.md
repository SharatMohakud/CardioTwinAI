# CardioTwin AI

**Intelligent cardiac digital twin with a multi-agent AI architecture.**

> **Disclaimer:** CardioTwin AI is a research and educational decision-support prototype. It is **not** a medical device and must not be used for diagnosis or treatment decisions.

CardioTwin AI builds a computational representation of a patient's cardiovascular state from clinical measurements, ECG signals and history. Specialised agents predict cardiac risk, analyse ECGs, monitor trends and run what-if simulations, coordinated by a LangGraph routing agent and shown in a Streamlit dashboard.

## Status

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | Architecture and environment setup | Done |
| 2 | Dataset discovery, data engineering, DB schema | Done |
| 3 | EDA and feature engineering | Done |
| 4 | Cardiac risk prediction models | Done |
| 5 | ECG deep learning | Done |
| 6 | Digital twin simulation | Done |
| 7 | Health monitoring agent + LangGraph routing | Done |
| 8 | FastAPI backend + PostgreSQL | Done |
| 9 | Streamlit dashboard | Done |
| 10 | Integration, testing, deployment prep | Not started |

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/AGENTS.md](docs/AGENTS.md), [docs/API.md](docs/API.md) and [docs/PROGRESS_LOG.md](docs/PROGRESS_LOG.md).

Ask a question (rule-based, no LLM or API key needed):

```powershell
python scripts/ask.py "Analyze the cardiac risk of patient cleveland-0001"
```

Run the REST API (needs PostgreSQL and `API_KEY` in `.env`; details in [docs/API.md](docs/API.md)):

```powershell
python -m alembic upgrade head
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Then open http://127.0.0.1:8000/docs, click **Authorize** and paste the key from `.env`.

Run the dashboard in a second PowerShell window while the API runs (details in [docs/DASHBOARD.md](docs/DASHBOARD.md)):

```powershell
python -m streamlit run dashboard/app.py
```

Then open http://127.0.0.1:8501. The dashboard only talks to the API; it reads `API_URL` and `API_KEY` from `.env`.

New here? Read the beginner's [user guide](docs/USER_GUIDE.md): how to start and stop, how to read every page,
and a 10-minute tour with six labelled synthetic demo patients (`python scripts/seed_demo_patients.py`).

## Tech stack

Python, Pandas, NumPy, SciPy, scikit-learn, XGBoost, PyTorch, LangGraph, FastAPI, Pydantic, PostgreSQL, SQLAlchemy, Alembic, Streamlit, Plotly, Matplotlib, Seaborn, pytest, Git/GitHub.

## Installation (Windows PowerShell)

Requirements: Windows 10/11, Python 3.11 or 3.12, Git. PostgreSQL is needed from Phase 2.

```powershell
cd "$env:USERPROFILE\CODE\CardioTwinAI"

# 1. Create and activate a virtual environment
py -3.12 -m venv .venv          # or: python -m venv .venv
.\.venv\Scripts\Activate.ps1
# If activation is blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned

# 2. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 3. Create your local settings
Copy-Item .env.example .env

# 4. Check the environment and run tests
python scripts/check_environment.py
python -m pytest -v
```

## Project structure

```
agents/  api/  config/  dashboard/  data/  data_engineering/  database/
digital_twin/  docs/  logs/  models/  notebooks/  scripts/  tests/
```

Details in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Data policy

- Only verified, licensed public datasets (planned: UCI Heart Disease, PTB-XL, MIT-BIH). Details are in [docs/DATASETS.md](docs/DATASETS.md); database setup is in [docs/DATABASE.md](docs/DATABASE.md).
- Datasets are not merged into fake patients. Synthetic test records are always labelled.
- Raw data, `.env` and model weights are never committed.

## Limitations

Prototype for learning and demonstration. Risk and ECG model results and limits are in [docs/MODEL_EVALUATION.md](docs/MODEL_EVALUATION.md). Simulations are model-based what-if estimates, not physiologically validated predictions; see [docs/DIGITAL_TWIN.md](docs/DIGITAL_TWIN.md).
