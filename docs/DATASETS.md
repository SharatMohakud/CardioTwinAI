# Datasets

Facts below were read from the publishers' pages on 2026-12-21, except where marked.
The datasets have different patients. They are never merged into one patient.

| | UCI Heart Disease | PTB-XL | MIT-BIH Arrhythmia |
| --- | --- | --- | --- |
| Used for | Risk models (Phase 4) | ECG model (Phase 5) | Optional, not used yet |
| Version | Donated 1988 | 1.0.3 (2022) | 1.0.0 (2005) |
| Licence | CC BY 4.0 | CC BY 4.0 | Check on its page before use |
| Contents | 4 hospital sites, 14 columns | 21,799 ten-second 12-lead ECGs, 18,869 patients | 48 half-hour 2-lead ECGs, 47 subjects |
| Full download | 126 KB | 1.7 GB zip, 3.0 GB unpacked | 73.5 MB zip |
| Phase 2 download | All | Metadata only, about 14 MB | Nothing |
| Phase 5 download | - | All 100 Hz signals, 511.5 MB. No 500 Hz files | Nothing |
| Source | [UCI](https://archive.ics.uci.edu/dataset/45/heart+disease) | [PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/) | [PhysioNet](https://physionet.org/content/mitdb/1.0.0/) |

## Commands

```powershell
python scripts/download_data.py   # to data/raw
python scripts/build_data.py      # to data/processed, with a *_quality.json report each
python scripts/make_splits.py     # needs the loaded database; writes the splits and docs/SPLITS.md
python scripts/download_ecg_samples.py   # optional: 10 sample ECGs for the plots in notebook 02
python scripts/download_ecg_100hz.py     # all 100 Hz ECG signals, 511.5 MB; run again to continue
python -m models.ecg.dataset             # filtered signals, heart rate and quality to data/processed/ecg (1 GB)

# Run the notebooks and save them as HTML in docs/eda
python -m nbconvert --execute --to html --output-dir docs/eda notebooks/01_clinical_eda.ipynb notebooks/02_ecg_eda.ipynb
```

PTB-XL files are checked against the publisher's SHA-256 list. UCI publishes no checksums.

## UCI Heart Disease: cleaning rules

- `?` and `-9` become missing.
- Blood pressure or cholesterol of 0 becomes missing, because 0 is impossible in a living patient.
- `has_disease` is true when `num` is 1-4, as the dataset authors define it.
- Exact repeat rows are flagged in `is_duplicate`, not deleted. Phase 3 must keep them in the same split as their originals.
- Nothing is imputed or scaled here. That happens after the split, to avoid leakage.

Limitations: data from the 1980s; few women; sites differ a lot in missing values, so site can act as
a shortcut for the model. Expected rows are 303 Cleveland, 294 Hungary, 123 Switzerland and 200 VA.
The UCI page only confirms the 303, but the downloaded files contain exactly these counts (checked 2026-12-21).

### Observed in the loaded data (2026-12-21)

Counted with SQL in PostgreSQL, after cleaning. The missing values include the zeros that were set to
missing: 1 blood pressure and 172 cholesterol values.

| | Cleveland | Hungary | Switzerland | VA Long Beach | Total |
| --- | --- | --- | --- | --- | --- |
| Records | 303 | 294 | 123 | 200 | 920 |
| With heart disease | 139 | 106 | 115 | 149 | 509 |
| Flagged as duplicate | 0 | 1 | 0 | 1 | 2 |
| Missing resting blood pressure | 0 | 1 | 2 | 57 | 60 |
| Missing cholesterol | 0 | 23 | 123 | 56 | 202 |
| Missing fasting blood sugar | 0 | 8 | 75 | 7 | 90 |
| Missing resting ECG | 0 | 1 | 1 | 0 | 2 |
| Missing max heart rate | 0 | 1 | 1 | 53 | 55 |
| Missing exercise angina | 0 | 1 | 1 | 53 | 55 |
| Missing ST depression | 0 | 0 | 6 | 56 | 62 |
| Missing ST slope | 0 | 190 | 17 | 102 | 309 |
| Missing major vessels | 4 | 291 | 118 | 198 | 611 |
| Missing thal | 2 | 266 | 52 | 166 | 486 |

Age, sex, chest pain type and diagnosis are complete. There are 726 male and 194 female records.
Switzerland has no usable cholesterol values, and major vessels and thal are mostly missing outside
Cleveland. Phase 3 must decide how to handle this.

## PTB-XL: cleaning rules

- Sex is coded 0 = male, 1 = female, the opposite of UCI. Both become `male` / `female`.
- Ages above 89 are published as 300 for privacy. They are stored as 90 with `age_over_89` = true.
- Labels are grouped into NORM, MI, STTC, CD and HYP using `scp_statements.csv`. A record can have several or none.
  The counts are compared with the published ones.
- Use folds 1-8 to train, 9 to validate and 10 to test, as the authors recommend. Validation fails if a patient is in two folds.
- Recording dates were shifted by the publishers. They only show order within one patient.

Limitations: recorded 1989-1996 on one manufacturer's devices; height and weight are often missing.

### Observed in the loaded data (2026-12-21)

- 21,799 ECG records from 18,869 patients (9,640 male, 9,229 female), as published.
- Records per class: NORM 9,514, MI 5,469, STTC 5,235, CD 4,898, HYP 2,649, as published.
  A record can be in several classes; 411 records are in none.
- Missing: height in 14,825 records (68.0%), weight in 12,378 (56.8%). Age, sex and report are never missing.
- 293 records have an age above 89. 5,743 records are not marked as validated by a human.
- No patient is in more than one fold. Each fold has 2,173 to 2,198 records.

### 100 Hz signals (Phase 5, 2026-12-21)

- 43,598 files (a header and a signal file per ECG), 511.5 MB. Every file matched the publisher's SHA-256 list.
- They come from PhysioNet's own AWS copy (`physionet-open.s3.amazonaws.com`), because it is faster.
- Each signal is band-pass filtered at 0.5-40 Hz, which also removes baseline wander. Values stay in mV.
- 411 records have no superclass. They get a heart rate and quality flags, but are left out of training and scoring,
  because an empty label would wrongly tell the model that nothing is present.
- Quality flags mark 20% of records: 4,322 baseline jumps, 54 with too few beats and 3 with a flat lead. Nothing is removed.

## Phase 3 decisions

Evidence: [clinical notebook](eda/01_clinical_eda.html), [ECG notebook](eda/02_ecg_eda.html), [split sizes](SPLITS.md).
Code: `data_engineering/features.py` and `data_engineering/splits.py`.

**Target.** `has_disease`, true when `num` is 1-4. 509 of 920 records (55.3%). `num` itself is never a feature.

**Feature variants**

| Variant | Rows | Features | Purpose |
| --- | --- | --- | --- |
| `main` | All 920 | 10, plus a missing-cholesterol flag | Main model |
| `main_no_flag` | All 920 | The same 10, no flag | Shows how much the flag matters |
| `cleveland` | 303 | All 13 | Comparison on the one nearly complete site |

- **Major vessels, thal and ST slope are left out of the main variants.** Outside Cleveland they are missing in 98%, 78%
  and 50% of records, so imputing them would mostly invent values.
- **Site is never a feature.** Disease rates run from 36.1% (Hungary) to 93.5% (Switzerland), so a model could score well
  by recognising the hospital. Site is used to stratify the split and must be used for a per-site evaluation in Phase 4.
- **The missing-cholesterol flag is a known risk.** Missing cholesterol goes with more disease overall (80.7% against 48.2%), but
  not within sites: 76.8% against 73.6% in VA Long Beach, 21.7% against 37.3% in Hungary. All 123 Swiss
  records lack it, so the flag mostly reveals the hospital. Phase 4 must compare `main` with `main_no_flag`, also on sites
  left out of training, and drop the flag if its gain does not carry over to them.
- Leaving out site does not remove all site information: imputed values also follow the site's missing pattern.
- **Preprocessing:** median and scaling for numbers, most frequent value and one-hot for categories. It is fitted on training
  rows only. Categories are fixed in code, so the output columns never depend on the training rows.

**Splits**

- UCI: 80% train, 20% test, seed 42, stratified by site and target. The two exact-duplicate pairs are kept together.
  In Phase 4, cross-validation must also group by `duplicate_group` from the split file.
- PTB-XL: folds 1-8 train, 9 validation, 10 test.
- Data quality and the feature choices above used all rows, including disease rates by missing value and site. Other
  relationships with the target were studied on training rows only.

## Synthetic demo patients (not a dataset)

`scripts/seed_demo_patients.py` adds six **invented** patients, DEMO-01 to DEMO-06, for learning the dashboard
(stories and numbers in [USER_GUIDE.md](USER_GUIDE.md)). They are stored in the `app_synthetic` dataset
("App-entered SYNTHETIC test patients", `is_synthetic = true`) and labelled synthetic in the dashboard and in
every measurement note. Values are chosen by hand inside the ranges the digital twin accepts, following common
adult reference ranges; they describe no real person. They are never used for training or evaluation:
`database/queries.py` reads only the UCI and PTB-XL datasets (checked by `tests/test_demo_patients.py`).
`--remove` deletes only these six and the results stored about them.

## Citations

- Janosi, A., Steinbrunn, W., Pfisterer, M., Detrano, R. Heart Disease. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
- Wagner, P., et al. (2022). PTB-XL, a large publicly available electrocardiography dataset (1.0.3). PhysioNet. https://doi.org/10.13026/kfzx-aw45
- Wagner, P., et al. (2020). PTB-XL: A Large Publicly Available ECG Dataset. Scientific Data. https://doi.org/10.1038/s41597-020-0495-6
