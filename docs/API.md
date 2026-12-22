# REST API

FastAPI service in front of the PostgreSQL database and the existing modules (risk model, ECG model,
digital twin, monitoring agent, LangGraph router). The API adds no medical logic of its own: every endpoint
calls the same Python function that the scripts and tests use.

Research and educational prototype, **not a medical device**. Predictions are model outputs; what-if results
are model-based estimates, not physiological simulations.

## Run it (PowerShell)

```powershell
.\.venv\Scripts\Activate.ps1
python -m alembic upgrade head        # creates the Phase 8 tables (migration 0004)
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

- Interactive docs (Swagger UI): http://127.0.0.1:8000/docs — click **Authorize** and paste the key.
- OpenAPI schema: http://127.0.0.1:8000/openapi.json, ReDoc: http://127.0.0.1:8000/redoc
- Stop the server with `Ctrl+C`.

## Authentication

Every endpoint except `/health` and the docs needs the header `X-API-Key`. The key is `API_KEY` in `.env`
(never committed). The comparison takes the same time however many characters match (`secrets.compare_digest`).
While `API_KEY` is empty or still `change_me`, every protected request gets `503`.

Make a new key (keep it secret; it is shown only in your own terminal):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

Then put it in `.env` as `API_KEY=...` and restart the server.

Load the key into a PowerShell session without typing it:

```powershell
$apiKey = ((Get-Content .env | Where-Object { $_ -like 'API_KEY=*' }) -replace '^API_KEY=', '').Trim()
$auth = @{ "X-API-Key" = $apiKey }
$base = "http://127.0.0.1:8000"
```

Note that PowerShell variable names ignore case: `$h` and `$H` are the same variable.

CORS allows only the Streamlit dashboard (`http://localhost:8501` and `http://127.0.0.1:8501`).

## Endpoints

`{id}` is the dataset's own patient id: `cleveland-0001` (UCI), `9898` (PTB-XL) or `app-000001` / `test-000001`
(app patients). If an id exists in more than one dataset, add `?dataset=...`.

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | API and database status, whether the models are trained (no key) |
| GET | `/patients` | List with `dataset`, `sex`, `search` (id prefix), `limit` (1-200), `offset` |
| POST | `/patients` | Create an app patient: `sex`, `is_synthetic`, optional `patient_id` |
| GET | `/patients/{id}` | One patient |
| PATCH | `/patients/{id}` | Change an app patient (dataset patients are read-only: 409) |
| GET | `/patients/{id}/measurements` | Stored measurement history, oldest first |
| POST | `/patients/{id}/measurements` | Add a measurement (app patients only); values checked against the twin's ranges |
| POST | `/risk/predict` | Risk from posted features (same fields as `predict_risk`); not stored |
| GET | `/patients/{id}/risk` | Risk from the latest stored values; `save=true` stores the twin and prediction |
| GET | `/patients/{id}/predictions` | Stored risk predictions, newest first |
| GET | `/patients/{id}/ecg` | Analyse the patient's latest PTB-XL ECG |
| GET | `/ecg/records/{ecg_id}/signal?seconds=10` | The measured 12-lead signal (0 < seconds <= 10) with R-peak times from lead II, for plotting |
| POST | `/ecg/records/{ecg_id}/analysis` | Analyse one stored PTB-XL ECG |
| POST | `/ecg/uploads` | Upload a WFDB `.hea` + `.dat` pair or a `.npy` array and analyse it |
| GET | `/ecg/uploads/{upload_id}` | A stored upload and its analysis |
| GET | `/patients/{id}/twin` | The digital twin (`ecg=true` also runs the ECG model) |
| POST | `/patients/{id}/simulations` | What-if run: `{"changes": {"systolic_bp": 130}, "save": true}` |
| GET | `/patients/{id}/simulations` | Saved what-if runs |
| POST | `/patients/{id}/sensitivity` | Risk while one value changes (at most 200 points); not stored |
| POST | `/patients/{id}/monitoring` | Run the monitoring rules; `save=true` stores the events |
| GET | `/patients/{id}/monitoring/events` | Stored monitoring events, newest first |
| POST | `/agent/query` | Ask the agents: `{"query": "...", "patient_id": null}`; answer, sections and trace |
| GET | `/agent/history` | Logged agent runs, newest first (`limit`, `patient_id`) |
| GET | `/analytics/summary` | Counts, class balance, model test metrics (from the model cards), recent runs |
| GET | `/analytics/models` | Model cards and stored test metrics of both models, and the figure names below (Phase 9) |
| GET | `/analytics/figures/{name}` | One evaluation figure (PNG) from a fixed allowlist; any other name is 404 (Phase 9) |

### App patients and measurements

Patients created through the API go into the dataset `app` (`is_synthetic` false) or `app_synthetic`
(`is_synthetic` true, ids `test-...`). Their values are stored in `app_measurements` with a measurement time,
so their twin has real dates and trends. UCI and PTB-XL rows can be read but never changed.

Every measurement value is optional, but at least one must be given. Ranges are those of the digital twin, e.g.
systolic 50-260 mmHg, heart rate 20-250 bpm, SpO2 50-100 %. Unknown fields are rejected.

### ECG uploads

`multipart/form-data` with field `files` (one or two files), optional `sampling_rate` and `patient_id`:

- WFDB: one `.hea` and one `.dat` with the same record name; the header must point to that `.dat`.
- NumPy: one `.npy` array of shape (samples, 12) in mV, leads in the order I, II, III, aVR, aVL, aVF, V1-V6;
  `sampling_rate` (Hz) is required. Files are loaded with `allow_pickle=False`.
- At most 5 MB per file; at least 5 seconds; no missing values; sampling rate 50-2000 Hz.

A rejected upload leaves nothing behind. Accepted files are kept in `data/uploads/ecg/<upload_id>/` (git-ignored)
with a row in `ecg_uploads` (path, size, SHA-256, analysis).

## Example calls (PowerShell)

After loading `$auth` and `$base` as above:

```powershell
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/patients?dataset=heart_disease&limit=2" -Headers $auth
Invoke-RestMethod "$base/patients/cleveland-0001/risk?save=false" -Headers $auth

$body = '{"changes": {"systolic_bp": 130}, "save": false}'
Invoke-RestMethod "$base/patients/cleveland-0001/simulations" -Method Post -Headers $auth -ContentType "application/json" -Body $body

$question = '{"query": "Analyze the cardiac risk of patient cleveland-0001"}'
(Invoke-RestMethod "$base/agent/query" -Method Post -Headers $auth -ContentType "application/json" -Body $question).answer

$patient = Invoke-RestMethod "$base/patients" -Method Post -Headers $auth -ContentType "application/json" -Body '{"sex": "female", "is_synthetic": true}'
$values = '{"systolic_bp": 138, "heart_rate": 74, "cholesterol": 210}'
Invoke-RestMethod "$base/patients/$($patient.patient_id)/measurements" -Method Post -Headers $auth -ContentType "application/json" -Body $values
```

Upload an ECG (`curl.exe` ships with Windows 10/11):

```powershell
curl.exe -H "X-API-Key: $apiKey" -F "files=@rec.hea" -F "files=@rec.dat" "$base/ecg/uploads"
curl.exe -H "X-API-Key: $apiKey" -F "files=@signal.npy" -F "sampling_rate=100" "$base/ecg/uploads"
```

Real responses from the project database (trimmed):

```text
GET /health
{"status":"ok","database":"ok","models":{"cardiac_risk":true,"ecg":true},"version":"0.8.0", ...}

GET /patients/cleveland-0001/risk?save=false
{"patient_id":"cleveland-0001","risk":{"probability":0.7181,"predicted_label":"heart_disease",
 "top_features":[{"feature":"st_depression","value":2.3,"contribution":0.7457,"effect":"raises"}, ...]}, ...}

POST /patients/cleveland-0001/simulations   {"changes":{"systolic_bp":130},"save":false}
run_id null, baseline 0.7181, scenario 0.7041, risk_difference -0.014

GET /patients/9898/ecg
ecg_id 12865, predicted STTC (0.8688), heart rate 81.9 bpm
```

## Errors

Every error has the same shape, with no stack trace. The request id is also in the `X-Request-ID` response header
and in the server log line for that request (you can send your own `X-Request-ID`).

```json
{"error": {"code": "not_found", "message": "no patient 'UCI-CLE-0001'", "request_id": "3bc6625e1477"}}
```

| Status | `code` | When |
| --- | --- | --- |
| 401 | `unauthorized` | Missing or wrong `X-API-Key` |
| 404 | `not_found` | Unknown patient, ECG record or upload |
| 409 | `conflict` | Changing a UCI/PTB-XL row, duplicate patient id, risk for a PTB-XL patient, ECG for a non-ECG patient |
| 409 | `no_measurements` | An app patient with no measurements yet |
| 422 | `validation_error` | Request does not match the schema (`details` lists each field) |
| 422 | `invalid_scenario`, `invalid_features`, `invalid_input`, `invalid_ecg` | Values out of range, bad upload |
| 500 | `internal_error` | Unexpected error; logged on the server with the request id |
| 503 | `model_not_trained`, `unavailable` | A model file is missing, or `API_KEY` is not set |

## Logging

Each request writes one line: request id, method, path, status and time in ms (through `config.setup_logging`,
so also to `logs/`). Keys and request bodies are not logged.

## Code layout

| File | Purpose |
| --- | --- |
| `api/main.py` | `create_app(engine, upload_dir)` app factory, CORS, routers; `app` for uvicorn |
| `api/deps.py` | Database session per request, API key check |
| `api/errors.py` | Error shape, exception handlers, request id and timing middleware |
| `api/services.py` | All database reads and writes for the API (routers contain no queries) |
| `api/schemas/` | Request and response models; results of existing modules reuse their own types |
| `api/routers/` | `patients.py`, `models.py` (risk, ECG, twin, simulations, monitoring), `general.py` (health, agent, analytics) |

## Tests

`tests/test_api.py` uses FastAPI's TestClient with synthetic rows, a small synthetic risk model and a fake ECG
analysis, on in-memory SQLite and, with `TEST_DATABASE_URL` set, on an empty throwaway PostgreSQL database.
They never use the project database. They check CRUD for app patients, 401/404/409/422/500 responses, that
risk, simulation and agent endpoints return the same results as calling the Python functions, agent history,
ECG upload validation and the analytics response.

## Limitations

- One shared API key; no user accounts or per-user permissions. Fine for a local prototype, not for deployment.
- HTTP only; put it behind HTTPS before using it beyond this computer.
- ECG analysis runs on the CPU inside the request, so a busy server answers other requests more slowly.
- No rate limiting.
