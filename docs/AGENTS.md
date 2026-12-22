# Agents and routing

> Rule-based: **no LLM is called and no API key is needed.** `LLM_PROVIDER=none` is the default. Research and
> educational prototype; answers are not medical advice.

One LangGraph graph (`agents/routing_agent/graph.py`) takes a question, picks the agents with keyword and
regular-expression rules, runs them one after another, and combines their results into one answer. Each run
is logged in `agent_execution_logs`.

```mermaid
flowchart TD
    Q[Question + optional patient] --> U[understand<br/>rule-based intents, patient id, what-if values]
    U -->|no patient / unknown patient| AGG
    U -->|no intent| FB[fallback<br/>lists what it can do]
    U --> NEXT{next planned agent}
    NEXT -->|what-if| TWIN[digital_twin_agent<br/>twin + simulator, saves the run]
    TWIN --> RISK
    NEXT -->|risk| RISK[risk_agent<br/>Phase 4 model, UCI only]
    NEXT -->|ECG| ECG[ecg_agent<br/>Phase 5 model, PTB-XL only]
    NEXT -->|trends / monitoring| MON[monitoring_agent<br/>thresholds.yaml, trends, data gaps]
    RISK --> NEXT2{more agents?}
    ECG --> NEXT2
    MON --> NEXT2
    NEXT2 -->|yes| NEXT
    NEXT2 -->|no| AGG[response_aggregator<br/>check, label, template answer + JSON]
    FB --> AGG
    AGG --> LOG[(agent_execution_logs<br/>health_monitoring_events)]
```

Agents always run in this order: digital twin, risk, ECG, monitoring. A failing agent is recorded and the
next one still runs; the aggregator always answers.

## Routing rules

| Agent | Chosen when the question contains | Needs |
| --- | --- | --- |
| `risk_agent` | risk, chance, probability, likely / likelihood, heart disease, predict, prognosis | a UCI patient |
| `ecg_agent` | ECG / EKG, electrocardiogram, rhythm, arrhythmia, HRV, heart rate variability, waveform, tracing | a PTB-XL patient |
| `digital_twin_agent` | what if, what happens, simulate, scenario, (digital) twin, or "if ... changes / were / drops / ..." **and** a value to change | a patient; risk only for UCI |
| `monitoring_agent` | trend, monitor, alert, warning, history, over time, health status, abnormal, flag, vitals, check-up, threshold | a patient |
| risk + ECG + monitoring | full / complete report, review or analysis; overview; everything; all agents | a patient |
| fallback | none of the above | |

- The digital twin route always **chains into the risk agent**.
- "What happens ..." without a value to change is not a what-if question.
- **Patient ids:** UCI `cleveland-0001`, `hungary-0042`, `switzerland-0005`, `va_long_beach-0012` (also written
  `Cleveland 1` or `VA-Long-Beach-12`); PTB-XL `patient 9898`, `PTB-XL patient #15709`. With "this patient",
  give the patient separately (`--patient`).
- **What-if values:** a parameter name followed by a number, e.g. "systolic blood pressure changes to 130",
  "cholesterol 200", "blood pressure from 145 to 120". Names: systolic / diastolic (blood) pressure, BP, SBP,
  cholesterol, max heart rate, (resting) heart rate, pulse, ST depression, oxygen saturation / SpO2, glucose,
  weight, age, and the UCI names (trestbps, chol, thalach, oldpeak). Ranges are checked by the simulator.
- **Wrong patient type:** an ECG question for a UCI patient or a risk question for a PTB-XL patient gives
  `not_applicable` with the reason, not an error.
- **Errors:** an unknown patient or a missing patient id stops before any agent runs and is explained.

**LLM hook.** `llm_classifier` in `agents/routing_agent/intents.py` is a marked, empty placeholder. If
`LLM_PROVIDER` is set to anything other than `none`, the rules are still used and the answer says so. Sending
patient data to an LLM provider would need the owner's explicit approval first. LangSmith tracing is switched
off (`LANGSMITH_TRACING=false`) so nothing leaves the computer.

## Agents

All return an `AgentResult` (`agents/common.py`): status `ok`, `not_applicable` or `error`, a summary, and
items, each with a value, unit, `source` (measured, predicted, simulated, imputed, unavailable) and origin
(dataset or model version).

| Agent | Code | What it does |
| --- | --- | --- |
| Risk | `agents/specialists.py: risk_agent` | `predict_risk` on the latest measurements; top contributions; also reports the latest stored prediction |
| ECG | `agents/specialists.py: ecg_agent` | `analyze_ecg` on the latest ECG: class probabilities, heart rate, HRV, signal quality |
| Digital twin | `agents/specialists.py: digital_twin_agent` | Builds the twin, runs the what-if and saves it to `simulation_runs` |
| Monitoring | `agents/monitoring_agent/` | Thresholds, change from baseline, trends, missing / unavailable / outdated data; saves events |
| Aggregator | `agents/response_aggregator/` | Validates results, adds agent and model to every item, writes the answer, adds the disclaimer |

## Monitoring rules

Configured in `agents/monitoring_agent/thresholds.yaml`, which cites the source of every limit.
**Configurable, educational, not clinical advice.** Guidelines apply them to repeated, standardised
measurements; these datasets have single readings.

| Value | Rule | Severity | Source |
| --- | --- | --- | --- |
| Systolic pressure | above 180 mmHg | critical | ACC/AHA 2017 hypertensive crisis |
| | 140 or more | warning | ACC/AHA 2017 stage 2 |
| | 130-139 | info | ACC/AHA 2017 stage 1 |
| Resting heart rate (ECG) | below 50 bpm / above 100 bpm | warning | ACC/AHA/HRS 2018 bradycardia, 2015 SVT guidelines |
| Total cholesterol | 240 mg/dL or more / 200-239 | warning / info | NCEP ATP III |
| SpO2 | below 94% | warning | BTS 2017 oxygen guideline (never recorded in these datasets) |
| Fasting blood sugar flag | above 120 mg/dL recorded | info | UCI definition (not a diabetes diagnosis) |
| ECG signal quality | not ok | warning | Phase 5 quality checks |
| HRV | present | info caveat | ESC/NASPE 1996: 5-minute recordings are standard |
| Change from the first stored value | SBP 20, cholesterol 40, heart rate 20, weight 5 | warning | project choice |
| Trend | at least 2 values; stable within SBP 5, cholesterol 10, heart rate 5, weight 1 | info | project choice |
| Fewer than 2 values | "insufficient history" | info | |
| Expected but not recorded / imputed | SBP, heart rate, cholesterol, SpO2 | info | |
| Latest date older than 365 days, or no dates | outdated / undated | info | project choice |

The ACC/AHA crisis limit is "above 180", so 180 itself is a warning and 181 is critical.
Imputed values are never judged, because they are typical training values rather than the patient's own.
For PTB-XL patients, heart rate, HRV and quality come from the Phase 5 ECG cache (`data/processed/ecg/index.csv`).

## Commands

```powershell
python -m alembic upgrade head          # adds agent_execution_logs and health_monitoring_events
python scripts/ask.py "Analyze the cardiac risk of patient cleveland-0001"
python scripts/ask.py "Analyze this patient's ECG" --patient 9898
python scripts/ask.py "What happens if cleveland-0001's systolic blood pressure changes to 130?"
python scripts/ask.py "Show the health trends for cleveland-0001" --json
python scripts/scan_monitoring.py --json docs/monitoring_scan.json   # all patients, nothing saved
```

## Monitoring results on the real data (2026-12-22)

From `scripts/scan_monitoring.py` ([monitoring_scan.json](monitoring_scan.json)); events are not saved by the scan.

| | UCI (920 patients) | PTB-XL (18,869 patients) |
| --- | --- | --- |
| Critical: systolic above 180 | 8 | not recorded |
| Warning: systolic 140 or more | 303 | not recorded |
| Warning: cholesterol 240 or more | 359 | not recorded |
| Warning: resting heart rate below 50 / above 100 | not recorded | 594 / 1,416 |
| Warning: ECG signal quality | | 3,797 |
| Warning: heart rate changed by 20 bpm or more | | 471 |
| Patients with a warning or critical flag | 541 (58.8%) | 5,314 (28.2%) |
| Trends (heart rate falling / rising / stable) | none: insufficient history | 767 / 672 / 672 |

UCI patients were referred for heart tests, so many high values are expected. PTB-XL dates are shifted for privacy
but all lie decades back, so every PTB-XL patient counts as outdated.

## Limitations

- Keyword rules miss unusual wording and can be fooled; the trace shows what was understood.
- One patient per question. Questions about groups of patients are not supported.
- The monitoring limits are simple single-reading rules, not a clinical early-warning score.
