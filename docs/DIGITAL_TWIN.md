# Digital twin

> **This is a model-based what-if tool, not a physiologically validated simulation.** It changes the inputs of the
> Phase 4 risk model and shows how the model's prediction responds. The model learned associations from people
> referred for heart tests in the 1980s. Associations are not causal effects: a lower predicted risk does not mean the
> change would lower the patient's real risk. Research and education only; not for medical decisions.

Code: `digital_twin/state.py` (the twin), `digital_twin/simulator.py` (what-if and sensitivity),
`digital_twin/storage.py` (saving). Tables: migration 0002, described in [DATABASE.md](DATABASE.md).

## What a twin holds

A twin belongs to **one patient of one dataset**. UCI Heart Disease and PTB-XL have different people, so they are
never combined. Every value is a parameter with `value`, `unit`, `source`, `source_dataset`, `timestamp` and `note`.

| Source | Meaning |
| --- | --- |
| `measured` | Read from a stored measurement. ECG heart rate and HRV are calculated from the stored signal. |
| `predicted` | A model output from measured values (cardiac risk, ECG classes) |
| `simulated` | A what-if value, or a model output made from what-if values |
| `imputed` | Not measured; the risk model fills in this typical training value (median or most frequent value) |
| `unavailable` | The dataset does not record it. There is no value, and none is invented. |

| Parameter | Unit | Valid range | UCI patient | PTB-XL patient | Risk model uses it |
| --- | --- | --- | --- | --- | --- |
| age | years | 18-120 | measured | measured | yes |
| sex | | | measured | measured | yes (cannot be changed) |
| chest_pain_type | code | 1-4 | measured | unavailable | yes |
| systolic_bp | mmHg | 50-260 | measured or imputed | unavailable | yes |
| diastolic_bp | mmHg | 30-150 | unavailable | unavailable | no |
| cholesterol | mg/dL | 50-700 | measured or imputed | unavailable | yes |
| fasting_blood_sugar_high | yes/no | | measured or imputed | unavailable | yes |
| fasting_glucose | mg/dL | 40-600 | unavailable | unavailable | no |
| resting_ecg | code | 0-2 | measured or imputed | unavailable | yes |
| max_heart_rate (exercise test) | bpm | 40-250 | measured or imputed | unavailable | yes |
| exercise_angina | yes/no | | measured or imputed | unavailable | yes |
| st_depression | mm | -5 to 10 | measured or imputed | unavailable | yes |
| st_slope, major_vessels, thal | code | | measured or unavailable | unavailable | no |
| heart_rate (resting, from ECG) | bpm | 20-250 | unavailable | measured | no |
| hrv_sdnn, hrv_rmssd | ms | 0-500 | unavailable | measured | no |
| spo2 | % | 50-100 | unavailable | unavailable | no |
| height, weight | cm, kg | 50-250, 20-300 | unavailable | measured or unavailable | no |
| cardiac_risk | probability | | predicted | unavailable | (output) |
| ecg_norm, ecg_mi, ecg_sttc, ecg_cd, ecg_hyp | probability | | unavailable | predicted | (output) |

The ranges come from the data cleaning rules (`PLAUSIBLE_RANGES`) where they exist; the others are wide limits of
what is possible in a living adult. They reject impossible input. They are not normal ranges.

- **UCI** has no dates, no SpO2, no glucose value (only the flag above 120 mg/dL), no diastolic pressure and no ECG
  signal. Its one blood pressure value is taken to be systolic.
- **PTB-XL** has no clinical risk factors, so there is **no risk prediction** for PTB-XL patients. Its dates are shifted
  for privacy; only their order within one patient is real. Ages above 89 are stored as 90.
- HRV comes from 10 seconds only, so SDNN and RMSSD are rough and not comparable with 5-minute values. Irregular beats
  can make them large.

## Baseline and history

- The baseline is built from the patient's **latest** stored record. Building it only reads the database.
- History lists all stored records, oldest first. UCI has one record per patient today and no dates, so the order of
  loading stands in for time. PTB-XL patients can have up to 10 ECGs, ordered by recording time.
- Values missing in the latest record are not taken from older records. They are `imputed` if the risk model needs
  them, otherwise `unavailable`.

## What-if scenarios

```python
from database.session import session_scope
from digital_twin.state import build_twin
from digital_twin.simulator import simulate, sensitivity

with session_scope() as session:
    twin = build_twin(session, "cleveland-0001")
    result = simulate(twin, {"systolic_bp": 130})
    sweep = sensitivity(twin, "systolic_bp", range(100, 181, 10))
```

Assumptions, which are also returned with every result:

1. Every value that is not changed keeps its baseline value.
2. Each change stands alone. In reality, changing one value (for example blood pressure with medicine) also changes
   others; the simulator does not model that.
3. Only the risk model's ten inputs can change the risk. Other values (SpO2, diastolic pressure, heart rate, HRV) can be
   set and are stored as `simulated`, and the result says that they cannot change the risk.
4. Changing age changes only the model input; real ageing changes other values too.
5. A changed value that was `imputed` or `unavailable` has no measured baseline, and the result says so.
6. The result is deterministic: the same twin and scenario always give the same numbers.

Names from the UCI files work too: `trestbps`, `chol`, `thalach`, `oldpeak`, `fbs`, `restecg`, `exang`, `cp`.
Unknown names, implausible values, a changed sex and a parameter set twice are rejected with a `ScenarioError`.

## Example: cleveland-0001 (real data, 2026-12-22)

`python scripts/demo_twin.py --patient cleveland-0001 --set trestbps=130` lowers the predicted risk from 0.7181 to
0.7041 (-0.0140). Changing one value at a time, with everything else at baseline:

| Value | Baseline | Predicted risk across the sweep |
| --- | --- | --- |
| systolic_bp 100 → 180 mmHg | 145 | 0.6751 → 0.7490 |
| cholesterol 150 → 350 mg/dL | 233 | 0.6457 → 0.8033 |
| max_heart_rate 100 → 190 bpm | 150 | 0.8542 → 0.5668 |
| st_depression 0 → 4 mm | 2.3 | 0.4427 → 0.8577 |

![Sensitivity to systolic blood pressure](digital_twin/sensitivity_systolic_bp.png)

The logistic regression changes smoothly with each value, so large swings show what the model weights most, not
what would happen in the body. A higher exercise heart rate lowers the risk, probably because fitter people reach higher rates
in the test; raising it on its own is not a treatment.

## Saving

`save_simulation` stores the baseline and scenario states, the run (changes, assumptions, risk difference) and both
risk predictions with the model name and version: `predicted` for the baseline, `simulated` for the scenario.
`save_twin` stores a baseline with its prediction. Neither changes measured rows, and both refuse to save if measured
rows were changed in the same session.

## Commands

```powershell
python -m alembic upgrade head    # adds the Phase 6 tables
python scripts/demo_twin.py --patient cleveland-0001 --set trestbps=130
python scripts/demo_twin.py --patient cleveland-0001 --sweep systolic_bp=100:180:10 --plot docs/digital_twin/sensitivity_systolic_bp.png --no-save
python scripts/demo_twin.py --patient 9898     # a PTB-XL patient; loads the ECG model
```

## Limitations

- The risk model's own limits apply: referred patients, 1980s data, weak at some sites
  (see [MODEL_EVALUATION.md](MODEL_EVALUATION.md)).
- Values outside the training data (for example cholesterol 600) are accepted if plausible, but the model extrapolates.
- No physiology: nothing links blood pressure, heart rate or medicines to each other or to time.
- UCI patients have one visit and no dates, so the history cannot show trends yet.
