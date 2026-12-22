# CardioTwin AI: user guide

This guide explains how to run the project and how to read what the dashboard shows.
It is written for a first-time user.

> CardioTwin AI is a research and learning prototype. It is **not a medical device**.
> Nothing it shows is a diagnosis or advice for a real person.

Contents:
1. [Start and stop](#1-start-and-stop)
2. [Demo patients](#2-demo-patients)
3. [The basic ideas](#3-the-basic-ideas)
4. [Page by page](#4-page-by-page)
5. [A 10-minute guided tour](#5-a-10-minute-guided-tour)
6. [Limits](#6-limits)
7. [Glossary](#7-glossary)

---

## 1. Start and stop

The project has two programs:

- the **API** (the back end, on port 8000), which reads the database and runs the models;
- the **dashboard** (the web pages, on port 8501), which only talks to the API.

Start the API first. Use two PowerShell windows, both opened in the project folder.

**Window 1: the API**

```powershell
cd "C:\Users\<you>\CODE\CardioTwinAI"
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Wait for `Uvicorn running on http://127.0.0.1:8000`.

**Window 2: the dashboard**

```powershell
cd "C:\Users\<you>\CODE\CardioTwinAI"
.\.venv\Scripts\Activate.ps1
python -m streamlit run dashboard/app.py
```

Open **http://127.0.0.1:8501** in your browser.

**To stop:** click in each window and press `Ctrl+C`.

### Common problems

| You see | What it means | What to do |
| --- | --- | --- |
| `No module named uvicorn` (or `streamlit`) | You used the system Python, not the project's | Run `.\.venv\Scripts\Activate.ps1` first. The prompt then starts with `(.venv)` |
| "The API is not reachable" in the dashboard | The API is not running | Start window 1 |
| "The API refused the key" | `API_KEY` in `.env` is wrong or empty | Put the same key in `.env` for both, then restart both |
| `address already in use` / port 8000 or 8501 is busy | An old copy is still running | Find it, then stop it (commands below) |

Find which program holds a port:

```powershell
Get-NetTCPConnection -LocalPort 8000 -State Listen | Select-Object OwningProcess
```

Stop it (put the number from the line above in place of 12345):

```powershell
Stop-Process -Id 12345
```

The dashboard keeps answers for up to a minute. Changes you make in the dashboard show at once. Changes made
outside it (for example by the demo script) show after a minute: wait, then press **R** on the page.

---

## 2. Demo patients

Six **invented** patients help you learn the dashboard. They are labelled synthetic everywhere and are never
used to train or test a model.

Add them (running it twice does not add them twice):

```powershell
python scripts/seed_demo_patients.py
```

Remove them (deletes only these six):

```powershell
python scripts/seed_demo_patients.py --remove
```

In the sidebar, choose the dataset **App test patients** and type `DEMO` in the search box.

| Patient | Story | What the dashboard shows (checked on 22 Dec 2026) |
| --- | --- | --- |
| DEMO-01 | Healthy young woman, 28. Normal blood pressure and cholesterol, very good exercise test | Risk **4.8 %**, label "no heart disease". No warnings |
| DEMO-02 | Man, 52, with high blood pressure (about 165/102) at every visit | Risk **36.6 %**. 1 warning (blood pressure). What-if: systolic 165 → 125 lowers the risk to **32.5 %** |
| DEMO-03 | Man, 63, high-risk profile: chest pain during exercise, big ST depression, low peak heart rate | Risk **98.9 %**, label "heart disease". Top factors: ST depression, chest pain type, exercise angina. 2 warnings |
| DEMO-04 | Woman, 58, **improving** over 6 monthly visits | Risk **7.7 %** now. Risk per visit, oldest first: 52 %, 44 %, 18 %, 13 %, 10 %, 8 %. Falling lines in the charts |
| DEMO-05 | Man, 55, **worsening** over 6 monthly visits | Risk **74.7 %** now. Risk per visit: 11 %, 16 %, 22 %, 32 %, 66 %, 75 %. 6 warnings |
| DEMO-06 | Woman, 47, many **missing** values (no exercise test, no cholesterol test) | Risk **9.2 %**. 6 risk inputs are **imputed** and 14 values **unavailable** |

The ECG pages need real ECGs. These real PTB-XL patients are good examples (not invented):

| PTB-XL patient | ECG | What you see |
| --- | --- | --- |
| **19475** | 59 | A normal ECG: NORM **0.97**, heart rate about 71 bpm, quality ok |
| **2560** | 947 | A heart attack pattern: MI **0.80**, heart rate about 73 bpm, quality ok |
| **19005** | 6 | A signal-quality warning ("baseline_jump"); the model still says NORM |

And two real UCI patients for the risk pages:

| UCI patient | What you see |
| --- | --- |
| **cleveland-0214** | Has heart disease (true label). Risk **69.3 %**. What-if: systolic 178 → 130 gives **64.5 %** |
| cleveland-0001 | Risk **71.8 %**, but the true label is *no* heart disease. A **false positive**: models make mistakes |

---

## 3. The basic ideas

### Patients and datasets

The project uses two public datasets. They contain **different people**. Nobody is in both.

| Dataset | What it has | What it is used for |
| --- | --- | --- |
| UCI Heart Disease (920 patients, 4 hospitals, 1988) | One record each: age, blood pressure, cholesterol, exercise test | Cardiac risk |
| PTB-XL (18,869 patients, 21,799 ECGs) | 10-second, 12-lead ECG recordings | ECG analysis |
| App patients / App test patients | Values you type in (test ones are synthetic) | Risk, monitoring, trends |

So a UCI patient has a risk score but no ECG, and a PTB-XL patient has an ECG but no risk score.
The pages tell you when something does not apply.

### Where every value comes from

Every number has a **source label**. This is the most important idea in the project.

| Label | Meaning | In charts |
| --- | --- | --- |
| **measured** | Recorded in the data | Solid |
| **predicted** | Output of a model | Outlined, see-through |
| **simulated** | Result of a what-if change you made | Dashed or cross-hatched |
| **imputed** | Missing, so the model used a typical value from its training data | Hatched |
| **unavailable** | Not recorded for this patient. Nothing is invented | Not drawn; "—" in tables |

### Probability, threshold and label

- The risk model gives a **probability** from 0 % to 100 %.
- The **threshold** is 50 %. At 50 % or more the **label** is "heart disease"; below, "no heart disease".
- The probability is more informative than the label. 49 % and 51 % are almost the same, but get different labels.
- It is the chance *for patients like those in the training data* (see the UCI caveat in [Limits](#6-limits)).

---

## 4. Page by page

The sidebar has the pages and the **patient selector**. Choose a dataset, type part of an id, and pick a patient.
Every page then uses that patient.

### Executive overview

What it shows: how many patients and records are stored, how many results were saved, the class balance of each
dataset, and how good each model is.

How to read it:
- **UCI diagnosis by site**: how many patients in each hospital had heart disease. Switzerland has almost only
  sick patients, so the mix is very different between hospitals.
- **PTB-XL diagnostic classes**: how many ECGs have each label. NORM (normal) is the most common. One ECG can have
  several labels.
- **ROC-AUC** (see glossary): 0.875 for risk and 0.928 for ECG. 0.5 is guessing, 1.0 is perfect, and above 0.85 is
  good for this kind of task.

### Patient management

What it shows: the list of patients, a patient's measurement history, and forms to add your own.

How to read it:
- Click a row, then **Open …** to make it the selected patient.
- **Measurement history** draws one small chart per value over time. All values here are measured (solid).
- UCI rows have no dates, so they are shown in stored order.
- You can only add data to app patients. UCI and PTB-XL are read-only.
- Keep "Synthetic test patient" switched on unless the person is real and has agreed.

### Cardiac risk analysis

What it shows: the predicted chance of heart disease for the selected UCI or app patient.

How to read it:
- **The gauge**: the probability. The marker shows the 50 % threshold.
- **Top factors**: which inputs pushed this prediction up (**raises**) or down (**lowers**), and by how much.
  A long bar means a big effect *on the model*. It is an explanation of the model, not of the body.
- **Model inputs and where they come from**: each input, its value and its source label. Check for **imputed**
  values: the more of them, the less the result says about this person.
- **Save this prediction** stores it in the database. Nothing is stored until you press it.
- **Try the model with your own values**: type values and see the result. Nothing is stored.

What is good or bad: below about 20 % is low, above 50 % is labelled heart disease. These are model numbers,
not medical categories.

### ECG analysis

What it shows: a PTB-XL patient's ECG, and what the ECG model and the signal checks found.

How to read it:
- **The 12 leads**: each line is one view of the heart's electrical activity over 10 seconds.
- **R-peaks**: the tall spike of each heartbeat. Triangles on lead II and dotted lines mark them.
  Evenly spaced peaks mean a regular rhythm.
- **Heart rate**: beats per minute from the R-peaks. 60–100 bpm at rest is the usual adult range.
- **SDNN** and **RMSSD** (heart rate variability): how much the time between beats changes. Healthy hearts vary a
  little. From 10 seconds these numbers are rough; the standard is 5 minutes.
- **Signal quality**: "ok" or a problem such as `baseline_jump` (the line suddenly shifts) or a flat lead.
  If quality is poor, trust the numbers less.
- **Class probabilities**: one bar per class (NORM, MI, STTC, CD, HYP). Each class has **its own threshold**
  (the marker). A bar above its marker means the model reports that class. Several classes can be reported at once.
- **Upload an ECG**: a WFDB file pair (.hea and .dat) or a .npy file. The file is stored on the API side.

### Digital twin simulation

The "digital twin" is the patient's latest values in one place, each with its source.

How to read it:
- **The counts**: how many values are measured, predicted, imputed and unavailable.
- **The table**: every value. Switch to **All parameters** to also see what is unavailable.
- **What if?**: change one or more values (for example systolic blood pressure) and press **Run what-if**.
  - The bars compare the risk now (**predicted**) with the risk after the change (**simulated**).
  - **Change in predicted risk** is the difference. Green means lower.
  - Saving is off by default. Turn it on to keep the run.
- **Sensitivity**: the risk while one value moves across a range and everything else stays the same.
  The dashed line is simulated. The dotted vertical line is the patient's current value.
  A steep line means the model reacts strongly to that value.

Important: a what-if shows **how the model reacts**. It does not show what would happen in a real body.
Lowering blood pressure in a real person changes other things too.

### Health monitoring

What it shows: simple rule checks on the latest measurements and on the trend over time.

How to read it:
- **Severity**:
  - **critical**: far outside the limit (for example systolic pressure above 180 mmHg);
  - **warning**: outside the limit (systolic 140 or more, cholesterol 240 or more, SpO2 below 94 %,
    resting heart rate below 50 or above 100);
  - **info**: worth knowing (systolic 130–139, cholesterol 200–239, a trend, a missing value).
- **Change from baseline**: a warning when a value moved a lot since the first visit (20 mmHg blood pressure,
  40 mg/dL cholesterol, 20 bpm heart rate, 5 kg weight). It fires **in either direction**, so an improving patient
  such as DEMO-04 also gets these warnings. It means "look at this", not "this is bad".
- The sentence under the counts lists only the flags from the limits. The **Info** box also counts trends and notes,
  so the two numbers can differ.
- **Save these events** stores them; then they appear on the **timeline** below.
- The limits are in `agents/monitoring_agent/thresholds.yaml`, with their sources. They are for learning,
  not clinical alarms.

### Multi-agent assistant

What it shows: a chat. Your question goes to a router that picks the right "agents" (risk, ECG, what-if,
monitoring). Their answers are combined.

How to read it:
- The grey box at the top of each answer lists **the steps** the agents took and how long each took.
- Then one short part per agent, with a table of values and their source labels.
- The routing uses keywords and templates, **not a language model**. Short, clear questions work best.
- Keep **Ask about the selected patient** on. The assistant finds UCI ids (`cleveland-0214`) and PTB-XL ids
  (`patient 2560`) in your text, but not app ids such as DEMO-03.
- Every question is saved in the agent history.

Questions to try:
- "Analyze the cardiac risk of this patient"
- "What happens if the systolic blood pressure changes to 130?"
- "Show the health trends for this patient"
- "Analyze this patient's ECG" (with a PTB-XL patient selected)
- "Analyze the cardiac risk of cleveland-0214" (with the toggle off)

### Model performance

What it shows: how well the two models did on test data they never saw during training. Nothing is recomputed.

How to read it:
- **ROC-AUC**: how well the model ranks sick above healthy. Risk model 0.875, ECG model 0.928 (average over classes).
- **Recall**: of the people who really had heart disease, how many the model found. 0.853 means 87 of 102.
- **Precision**: of the people the model flagged, how many really had it. 0.813 means 87 of 107.
- **Confusion matrix**: four boxes. Top-left: correctly said healthy. Bottom-right: correctly found.
  Top-right: false alarms. Bottom-left: missed cases.
- **By hospital**: results per hospital. Small hospitals have few test patients, so their numbers are uncertain.
- **ECG per class**: HYP (hypertrophy) is the hardest class. MI misses 147 of 550 heart-attack ECGs in the test set.

### Agent execution history

What it shows: every question asked to the assistant.

How to read it:
- The status: **ok** (all agents worked), **partial** (some failed), **fallback** (no agent matched), **failed**.
- Click a row to see its steps as a bar chart. Long bars are the slow steps.

---

## 5. A 10-minute guided tour

Before you start: both programs are running and the demo patients are added (section 2).

1. **Overview (1 min).** Open *Executive overview*. Note: 920 UCI patients, 18,869 PTB-XL patients,
   ROC-AUC 0.875 (risk) and 0.928 (ECG).
2. **A healthy person (1 min).** Sidebar: dataset *App test patients*, search `DEMO-01`.
   Open *Cardiac risk analysis*. Expect about **5 %**, label "no heart disease". The top factors are mostly
   "lowers".
3. **A high-risk person (1 min).** Pick `DEMO-03`. Expect about **99 %**. The top factors are ST depression,
   chest pain type and exercise angina, all "raises".
4. **Missing values (1 min).** Pick `DEMO-06`. Expect about **9 %**. Open *Model inputs and where they come from*:
   six inputs are **imputed**. Ask yourself: how much do I trust this number?
5. **A what-if (1.5 min).** Pick `DEMO-02`, open *Digital twin simulation*. Set systolic BP to 125 and press
   *Run what-if* (leave saving off). Expect **36.6 % → 32.5 %**. Look at the sensitivity curve: it rises with
   blood pressure.
6. **Trends (1.5 min).** Pick `DEMO-04`, open *Patient management*: the history lines fall. Then pick `DEMO-05`
   and open *Health monitoring*: **6 warnings**, rising lines. Note that DEMO-04 also gets "change from baseline"
   warnings, because its values changed a lot (for the better).
7. **ECG (1.5 min).** Dataset *PTB-XL ECG*, search `19475`. Open *ECG analysis*: regular R-peaks, about 71 bpm,
   NORM 0.97. Then `2560`: MI 0.80. Then `19005`: a quality warning ("baseline_jump").
8. **The assistant (1 min).** Pick `cleveland-0214`. Open *Multi-agent assistant*, click the *Risk* suggestion.
   See the steps and the source labels. Then open *Agent execution history*: your question is at the top.
9. **Honesty check (0.5 min).** Pick `cleveland-0001`: risk 71.8 %, but this patient did *not* have heart
   disease. Models make mistakes. Open *Model performance* to see how often (the confusion matrix).

---

## 6. Limits

Say these yourself when you present the project:

- **Not a diagnosis.** It is a learning prototype. It is not tested or approved for real patients.
- **UCI is a referral population.** The risk model learned from people sent for a heart test in 1988.
  Most of them had symptoms. Its percentages do not apply to the general public.
- **What-if is not cause and effect.** It shows how the model reacts to a changed number.
- **No one is in both datasets.** So no patient has both a risk score and an ECG result.
- **ECG model mistakes.** It misses some heart attacks (147 of 550 MI ECGs in the test set) and gives more false
  alarms for older people.
- **10-second ECGs.** Heart rate variability from 10 seconds is rough.
- **Demo patients are invented.** Their numbers show how the dashboard works, nothing about real people.

---

## 7. Glossary

| Term | Plain meaning |
| --- | --- |
| API | The back-end program the dashboard asks for data. Runs on port 8000 |
| Digital twin | All of a patient's latest values in one place, each with its source |
| Probability | The model's estimated chance, 0–100 % |
| Threshold | The cut-off that turns a probability into a yes/no label |
| Label | The yes/no answer (e.g. "heart disease") after the threshold |
| Top factors | The inputs that moved this prediction most (a model explanation) |
| Imputed | A missing value filled in with a typical training value |
| ROC-AUC | How well a model ranks positive cases above negative ones. 0.5 = guessing, 1.0 = perfect |
| Recall (sensitivity) | Share of real cases the model found |
| Precision | Share of the model's alarms that were real cases |
| Confusion matrix | Table of correct answers, false alarms and missed cases |
| Systolic / diastolic BP | The top / bottom blood pressure number, in mmHg |
| ST depression | How far part of the ECG drops during exercise, in mm. Larger can mean poor blood flow to the heart |
| Exercise angina | Chest pain during the exercise test |
| Max heart rate | The highest heart rate reached in the exercise test. Low values can be a warning sign |
| SpO2 | Oxygen saturation of the blood, in %. 95–100 % is usual |
| ECG lead | One view of the heart's electrical signal. A 12-lead ECG has 12 views |
| R-peak | The tall spike of each heartbeat in the ECG |
| HRV, SDNN, RMSSD | Heart rate variability: how much the time between beats changes |
| NORM, MI, STTC, CD, HYP | ECG classes: normal, myocardial infarction (heart attack), ST/T change, conduction disturbance, hypertrophy |
| Sensitivity curve | Risk drawn while one value changes and the rest stay the same |
| Change from baseline | Difference between the first and the latest visit |
| Synthetic | Invented data, not a real person |
