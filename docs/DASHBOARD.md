# Dashboard (Phase 9)

For a plain-language explanation of every page and a guided tour, see [USER_GUIDE.md](USER_GUIDE.md).

A multi-page Streamlit + Plotly dashboard for CardioTwin AI. It is a research and educational prototype, not a
medical device, and every page says so.

**The dashboard talks only to the FastAPI backend.** It never opens the database or loads a model. A test
(`test_dashboard_imports_no_database_or_model_code`) fails if any file in `dashboard/` imports `database`,
`models`, `agents`, `digital_twin`, `api`, `data_engineering`, `sqlalchemy`, `torch`, `sklearn` or `psycopg`.

## How to run (Windows PowerShell)

The API must be running first. Use two PowerShell windows, both in the project folder:

```powershell
# window 1: the API
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

```powershell
# window 2: the dashboard
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard/app.py
```

Then open http://127.0.0.1:8501. Press `Ctrl+C` in each window to stop it.

Settings come from `.env` (see `.env.example`):

| Setting | Default | Meaning |
| --- | --- | --- |
| `API_URL` | `http://127.0.0.1:8000` | Where the API runs |
| `API_KEY` | none | Sent as `X-API-Key`; the same key the API checks |
| `API_TIMEOUT_S` | `60` | Seconds before a request gives up |

The key is never shown in the dashboard, its error messages or its logs. If the key is wrong, the page says
"The API refused the key" and asks you to check `API_KEY` in `.env`.

## Pages

The sidebar has the page list and the **shared patient selector**. Choose a dataset (UCI Heart Disease,
PTB-XL ECG, App patients, App test patients), type part of a patient id to search, and pick the patient. The
choice is kept in `st.session_state` and used by every page. The badges under it show the dataset and whether the
patient is synthetic.

| Page | What it shows |
| --- | --- |
| Executive overview | Patient and record counts per dataset, stored results, UCI diagnosis by hospital, PTB-XL diagnostic classes, test ROC-AUC of both models, the five latest agent runs |
| Patient management | Filterable, paged patient list (dataset, sex, id search); select a row and open it in the sidebar; measurement history chart and table; forms to create an app patient and add a measurement (app patients only; UCI and PTB-XL are read-only) |
| Cardiac risk analysis | UCI referral-population caveat; risk gauge with the threshold, top factors, the model inputs with their source labels, saved predictions, a "Save this prediction" button; a form to try the model with your own values (not stored). PTB-XL patients get an explanation instead |
| ECG analysis | For PTB-XL patients: pick one of their ECGs, 12-lead viewer of the first 10 s with R-peaks marked on lead II, heart rate, SDNN, RMSSD, signal quality, class probabilities with each class's threshold. Upload of a WFDB (.hea + .dat) or .npy ECG for anyone. UCI patients get an explanation for the stored-ECG part |
| Digital twin simulation | Every twin parameter with its value, unit and source; counts of measured / predicted / imputed / unavailable values; what-if form (blood pressure, cholesterol, max heart rate, ST depression, age, exercise angina, fasting blood sugar) with baseline vs what-if bars and the change; a sensitivity curve; saved what-if runs. Saving a run is off by default |
| Health monitoring | Runs the monitoring rules now (not saved unless you press "Save these events"): critical / warning / info counts, the findings table; saved events on a timeline; vital-sign history |
| Multi-agent assistant | Chat. Each answer shows the steps the agents took (with timings), each agent's summary, a results table with the source of every value, errors and notes. Suggestion chips for a first question. Every question is logged by the API in `agent_execution_logs` |
| Model performance | Risk model: test metrics, confusion matrix, all four candidate models on the same features, per-hospital table, ROC/calibration and coefficient figures. ECG model: macro metrics, per-class bars, per-class confusion matrices, evaluation figures. All numbers come from the stored model cards and metrics files; nothing is recomputed |
| Agent execution history | Logged agent runs (last 20 to 200, optionally for the selected patient only), status counts, median time; select a run to see its steps as a bar chart and table, and its errors |

## Labels

The same source labels are used everywhere, in tables, badges and charts:

| Source | Badge | In charts |
| --- | --- | --- |
| measured | blue | solid lines and bars |
| predicted (model output) | violet | outlined, see-through bars |
| simulated (what-if) | orange | dashed lines, cross-hatched bars |
| imputed (filled in with a typical training value) | grey | hatched bars |
| unavailable (not recorded in this dataset) | grey | not drawn; shown as "—" in tables |

Pages explain when a feature does not apply instead of failing: PTB-XL has no clinical risk factors, so risk and
what-if are not available for PTB-XL patients; UCI has no ECG signals.

## Design decisions

- **`app_pages/`, not `pages/`.** The app uses `st.navigation` with `st.Page` entries, which gives sections,
  icons and short descriptions in the sidebar. A folder called `pages/` would make Streamlit also build its old
  automatic navigation, so the page scripts live in `dashboard/app_pages/`.
- **Plotly charts.** Plotly was the chosen chart library. All charts are built in `dashboard/charts.py` (pure
  functions, no Streamlit), so they can be tested on their own. Every chart and table has an `alt` description for
  screen readers.
- **One API client.** `dashboard/api_client.py` wraps httpx with a timeout and turns every failure into one
  `ApiError` with a plain message: API not running (with the command to start it), timeout, wrong key (401),
  not found (404), not possible (409), invalid input (422, with the field list), server error (500, with the
  request id to look up in the API log). It has no Streamlit import.
- **Caching.** Reads are cached for 60 seconds (`st.cache_data`); any write (new patient, measurement, saved
  prediction, saved run, saved events, agent question, upload) clears the cache, so every page shows the new
  data at once.
- **Read-only endpoints added in Phase 9.** The dashboard needed three things the Phase 8 API did not offer:
  `GET /ecg/records/{id}/signal` (the measured signal and R-peaks for the viewer),
  `GET /analytics/models` (model cards and stored test metrics) and `GET /analytics/figures/{name}` (evaluation
  PNGs from a fixed allowlist). None of them writes anything.
- **Theme.** `.streamlit/config.toml` sets a calm teal-and-slate palette in light and dark mode, the server
  address 127.0.0.1:8501 and no usage statistics.

## Tests

`tests/test_dashboard.py` (40 tests):

- the API client: API down, timeout, 401 (the key never appears in the message), 404, 409, 422 with field
  details, 500 (server text hidden, request id shown), 503 and a non-JSON error;
- the static import check above and that all nine pages are registered;
- chart styles for each source and the R-peak markers;
- every page renders without an exception or error for a UCI and for a PTB-XL patient, using Streamlit's
  `AppTest` against the real FastAPI app on synthetic rows in an in-memory SQLite database;
- the ECG page draws the 12-lead viewer and the class chart; the risk page draws the gauge and factors;
- creating a synthetic app patient and adding a measurement through the forms;
- a what-if run with saving off stores nothing; an assistant question is answered, logged and appears on the
  history page;
- with the API down, or with a wrong key, pages show the error message instead of crashing.

Run them with `python -m pytest tests/test_dashboard.py`. The manual click-through checklist is in
[TESTING.md](TESTING.md).

## Limitations

- Single user, local only. There is no login; anyone who can open port 8501 on this computer can use the API
  key through the dashboard. Keep both servers on 127.0.0.1.
- The ECG viewer shows the first 10 seconds at 100 Hz (the resolution stored in this project).
- Patient search lists at most 200 matches in the sidebar; the Patient management page pages through all of them.
- The assistant is rule-based (keyword routing and templates, no language model), so it understands only the
  question types listed in [AGENTS.md](AGENTS.md).
- Charts are checked by tests for content, not by pixel; layout was checked by hand in a browser at about
  1200 px width.
