# Database

PostgreSQL, accessed with SQLAlchemy (`database/models.py`) and changed only through Alembic migrations.

```mermaid
erDiagram
    datasets ||--o{ patients : contains
    patients ||--o{ clinical_records : "UCI"
    patients ||--o{ ecg_records : "PTB-XL"
    patients ||--o{ digital_twin_states : "Phase 6"
    digital_twin_states ||--o{ simulation_runs : "baseline and scenario"
    simulation_runs ||--o{ cardiac_risk_predictions : "when simulated"
    digital_twin_states ||--o{ cardiac_risk_predictions : "made from"
```

| Table | One row is |
| --- | --- |
| `datasets` | A source, with version, licence and an `is_synthetic` flag |
| `patients` | A person within one dataset |
| `clinical_records` | One set of UCI clinical measurements |
| `ecg_records` | One ECG's metadata and file paths; the signal stays in files |
| `digital_twin_states` | A saved twin, `baseline` or `scenario`, with every value and its source (JSON) |
| `simulation_runs` | One what-if run: the two states, the changes, the assumptions and the risk difference |
| `cardiac_risk_predictions` | One risk model output, with model name and version, inputs and imputed inputs |
| `agent_execution_logs` | One question to the agents: intents, agents run, trace with timings, errors, status (migration 0003) |
| `health_monitoring_events` | One monitoring finding, with severity, rule, value source and rules version (migration 0003) |
| `app_measurements` | One set of values entered through the API for an app patient, with its measurement time (migration 0004) |
| `ecg_uploads` | One uploaded ECG: format, stored path under `data/uploads/ecg/`, rate, size, SHA-256 and the analysis (migration 0004) |

The first four tables hold measured data; the others hold what the models, simulations and agents produce.

## Design decisions

- A patient belongs to exactly one dataset, so unrelated datasets cannot be merged by accident.
- Measured data and model output are kept in separate tables. The digital twin only inserts into its own
  tables and refuses to save if measured rows were changed in the same session. Agent logs come in a later phase.
- `cardiac_risk_predictions.source` is `predicted` (from measured values) or `simulated` (from what-if values).
  A simulated prediction must belong to a simulation run; the database enforces this.
- `python -m alembic downgrade 0001` removes only the three Phase 6 tables and what is saved in them.
- Patients entered through the API go into their own datasets: `app` (real people, `is_synthetic` false) and
  `app_synthetic` (test and demo patients, `is_synthetic` true). Their values go into `app_measurements`, never
  into `clinical_records`, and the API refuses to change UCI or PTB-XL rows.
- Uploaded ECG files stay in `data/uploads/ecg/<upload id>/` (git-ignored); `ecg_uploads` stores the path, not the signal.
- Each dataset loads in one transaction. A failed load leaves nothing behind.
- `--replace` deletes the dataset and everything linked to its patients, then loads it again.

## Codes in `clinical_records`

| Column | Values |
| --- | --- |
| `chest_pain_type` | 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| `resting_ecg` | 0 normal, 1 ST-T abnormality, 2 left ventricular hypertrophy |
| `st_slope` | 1 up, 2 flat, 3 down |
| `thal` | 3 normal, 6 fixed defect, 7 reversible defect |
| `major_vessels` | 0-3 vessels coloured by fluoroscopy |
| `diagnosis_num` | 0 no disease, 1-4 disease present |

## Set up on Windows

Each of the first two commands asks for passwords: a new one for `cardiotwin`, then the one for `postgres`.

```powershell
createuser -h localhost -U postgres --pwprompt cardiotwin
createdb -h localhost -U postgres -O cardiotwin cardiotwin
```

Put the new password in `DATABASE_URL` in `.env` (characters such as `@`, `/` and `%` must be URL-encoded), then:

```powershell
python -m alembic upgrade head
python scripts/build_data.py --load-db
```

After changing a model, run `python -m alembic revision --autogenerate -m "what changed"` and review the file.

## Tests

The tests use in-memory SQLite. The PostgreSQL tests are skipped unless `TEST_DATABASE_URL` points to an
**empty throwaway** database. Never point it at real data: the tests create and drop tables.
