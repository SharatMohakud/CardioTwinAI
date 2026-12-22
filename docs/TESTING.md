# Testing

## Automated tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest
```

Tests use synthetic rows in SQLite by default. PostgreSQL variants run only when `TEST_DATABASE_URL` points to
a throwaway database (never the project database), for example a temporary server started with `initdb` and
`pg_ctl`. Without it they are reported as skipped.

| File | Covers |
| --- | --- |
| `tests/test_api.py` | Every API endpoint, auth, errors, uploads, migrations |
| `tests/test_dashboard.py` | Dashboard API client, charts, every page in `AppTest`, no direct database or model imports |
| other `tests/test_*.py` | Data engineering, features, models, ECG, digital twin, agents |

## Manual dashboard click-through

Start the API and the dashboard as in [DASHBOARD.md](DASHBOARD.md), open http://127.0.0.1:8501 and tick each line.
Writes go to the project database, so use a synthetic app test patient for the form checks.

**Every page**
- [ ] The disclaimer is under the page title.
- [ ] No red error box when the API is running.
- [ ] Switching pages keeps the patient chosen in the sidebar.

**Sidebar**
- [ ] Changing the dataset lists that dataset's patients; the count caption changes.
- [ ] Typing part of an id (e.g. `cleveland-01`, or `98` for PTB-XL) narrows the list.
- [ ] The badges show the dataset and, for test patients, "synthetic".

**Executive overview**
- [ ] Counts match `GET /analytics/summary` in Swagger.
- [ ] Both class balance charts and both model cards are shown.

**Patient management**
- [ ] Filters and paging change the table; selecting a row and pressing "Open …" changes the sidebar patient.
- [ ] Create a patient with "Synthetic test patient" on: it becomes the selected patient (`test-…`).
- [ ] Add a measurement for it: the success message appears and the history chart shows the value.
- [ ] For a UCI or PTB-XL patient the measurement form says the records are read-only.

**Cardiac risk analysis**
- [ ] The UCI referral-population caveat is shown.
- [ ] UCI patient: gauge, top factors and the inputs table with source labels.
- [ ] PTB-XL patient: an explanation instead of a prediction.
- [ ] The manual form gives a prediction and stores nothing.

**ECG analysis**
- [ ] PTB-XL patient: 12 leads, R-peak markers on lead II, heart rate, HRV, quality, class probabilities.
- [ ] Choosing another ECG of the same patient redraws everything.
- [ ] UCI patient: an explanation for the stored-ECG part.
- [ ] Uploading a wrong file shows a clear "The input was not accepted" message.

**Digital twin simulation**
- [ ] Measured / predicted / imputed / unavailable counts and the parameter table.
- [ ] What-if with save off: bars (predicted solid-outlined vs simulated cross-hatched) and the change.
- [ ] The sensitivity curve is dashed and marks the current value.
- [ ] PTB-XL patient: what-if explains why it is not available.

**Health monitoring**
- [ ] Counts and findings appear; "not saved yet" is shown.
- [ ] Saved events appear on the timeline after "Save these events" (test patient only).

**Multi-agent assistant**
- [ ] A suggestion chip asks a question; the answer shows steps, sections and source labels.
- [ ] Turning off "Ask about the selected patient" and asking without a patient id still gives an answer (no red error box).

**Model performance**
- [ ] Risk: metrics, confusion matrix, model comparison, per-hospital table, two figures.
- [ ] ECG: metrics, per-class bars, five confusion matrices, two figures.

**Agent execution history**
- [ ] The latest question from the assistant is at the top; selecting it shows its steps.

**Failure handling**
- [ ] Stop the API: pages show "The API is not reachable" with the start command, and no crash.
- [ ] Put a wrong `API_KEY` in `.env` and restart the dashboard: pages show "The API refused the key" and the key
      is not displayed.
