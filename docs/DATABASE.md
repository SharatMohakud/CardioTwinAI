# Database

PostgreSQL, accessed with SQLAlchemy (`database/models.py`) and changed only through Alembic migrations.

```mermaid
erDiagram
    datasets ||--o{ patients : contains
    patients ||--o{ clinical_records : "UCI"
    patients ||--o{ ecg_records : "PTB-XL"
```

| Table | One row is |
| --- | --- |
| `datasets` | A source, with version, licence and an `is_synthetic` flag |
| `patients` | A person within one dataset |
| `clinical_records` | One set of UCI clinical measurements |
| `ecg_records` | One ECG's metadata and file paths; the signal stays in files |

## Design decisions

- A patient belongs to exactly one dataset, so unrelated datasets cannot be merged by accident.
- These tables hold measured data only. Predictions, simulations and agent logs get their own tables in the
  phases that define them.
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
