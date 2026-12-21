This page covers two models: the cardiac risk models, and then the [ECG model](#ecg-model-evaluation).

# Cardiac risk models: evaluation

> Research and educational prototype. Not a diagnostic tool.

Trained on 2026-12-21 with `python -m models.cardiac_risk.train`. All numbers come from
[metrics.json](model_evaluation/metrics.json); settings are in [model_card.json](model_evaluation/model_card.json).

## Result

**Saved model: logistic regression, all four sites, 10 features, without the missing-cholesterol flag.**
On the 184 test records its ROC-AUC is **0.875 (0.820-0.921)**, with recall 0.853 and
precision 0.813. It misses 15 of 102 people with disease and wrongly flags 20 of 82 without.

- **Algorithm:** highest cross-validated ROC-AUC on the main variant (0.889). The differences between the four
  models (0.879-0.889) are smaller than the variation between folds, so no model is clearly better. Its recall (0.845) is
  in line with the others.
- **Flag:** see below. The choice was made before the test rows were used.

## Method

- Frozen Phase 3 split: 736 training and 184 test records, seed 42.
- Tuning: 5-fold cross-validation on training rows, stratified by site and target, duplicate rows kept together.
- All preprocessing is refitted inside every fold.
- The test rows were used only after every choice was made. Disease is predicted from a probability of 0.5.
- The CV scores are those of the best settings, so they are slightly optimistic.

## Cross-validation (training rows)

| Data | Model | CV ROC-AUC | CV recall | CV Brier |
| --- | --- | --- | --- | --- |
| Main, with flag | Logistic regression | 0.889 ± 0.024 | 0.845 | 0.134 |
| Main, with flag | Random forest | 0.881 ± 0.018 | 0.838 | 0.139 |
| Main, with flag | Gradient boosting | 0.879 ± 0.019 | 0.843 | 0.143 |
| Main, with flag | XGBoost | 0.880 ± 0.019 | 0.838 | 0.141 |
| Main, no flag | Logistic regression | 0.882 ± 0.018 | 0.838 | 0.139 |
| Main, no flag | Random forest | 0.877 ± 0.017 | 0.848 | 0.147 |
| Main, no flag | Gradient boosting | 0.874 ± 0.017 | 0.843 | 0.146 |
| Main, no flag | XGBoost | 0.875 ± 0.013 | 0.828 | 0.143 |
| Cleveland only | Logistic regression | 0.908 ± 0.021 | 0.757 | 0.124 |
| Cleveland only | Random forest | 0.898 ± 0.032 | 0.775 | 0.136 |
| Cleveland only | Gradient boosting | 0.882 ± 0.023 | 0.775 | 0.139 |
| Cleveland only | XGBoost | 0.889 ± 0.022 | 0.785 | 0.134 |

## Does the missing-cholesterol flag help?

**Only at hospitals the model has already seen.** With logistic regression the flag adds 0.006 to CV ROC-AUC. When a whole site
is left out of training and used for scoring, the flag lowers the average by 0.007. All four models
score lower with the flag on left-out sites. This fits the Phase 3 finding that the flag mostly reveals the hospital, so the
saved model does not use it, following the rule set in Phase 3. The differences are small and there are only
four sites, so this is a cautious choice, not proof.

Average ROC-AUC on left-out sites (training rows only):

| Model | With flag | Without flag | Cleveland, no flag | Hungary, no flag | Switzerland, no flag | VA Long Beach, no flag |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.805 | 0.812 | 0.853 | 0.897 | 0.746 | 0.754 |
| Random forest | 0.802 | 0.817 | 0.851 | 0.894 | 0.777 | 0.744 |
| Gradient boosting | 0.797 | 0.800 | 0.837 | 0.857 | 0.769 | 0.738 |
| XGBoost | 0.801 | 0.806 | 0.851 | 0.875 | 0.755 | 0.745 |

On the test rows the version with the flag scores higher (0.890 against 0.875). That is expected, because the
test rows come from the same four hospitals. The choice was not changed after seeing this.

## Test results

| Data | Model | ROC-AUC (95% CI) | Accuracy | Precision | Recall | F1 | Brier | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Main, with flag | Logistic regression | 0.890 (0.839-0.935) | 0.815 | 0.827 | 0.843 | 0.835 | 0.129 | 64 / 18 / 16 / 86 |
| Main, with flag | Random forest | 0.880 (0.825-0.928) | 0.810 | 0.802 | 0.873 | 0.836 | 0.136 | 60 / 22 / 13 / 89 |
| Main, with flag | Gradient boosting | 0.885 (0.832-0.933) | 0.832 | 0.826 | 0.882 | 0.853 | 0.135 | 63 / 19 / 12 / 90 |
| Main, with flag | XGBoost | 0.882 (0.828-0.931) | 0.837 | 0.821 | 0.902 | 0.860 | 0.133 | 62 / 20 / 10 / 92 |
| Main, no flag | Logistic regression | 0.875 (0.820-0.921) | 0.810 | 0.813 | 0.853 | 0.833 | 0.140 | 62 / 20 / 15 / 87 |
| Main, no flag | Random forest | 0.870 (0.816-0.919) | 0.793 | 0.796 | 0.843 | 0.819 | 0.145 | 60 / 22 / 16 / 86 |
| Main, no flag | Gradient boosting | 0.876 (0.823-0.925) | 0.821 | 0.822 | 0.863 | 0.842 | 0.140 | 63 / 19 / 14 / 88 |
| Main, no flag | XGBoost | 0.878 (0.825-0.925) | 0.815 | 0.804 | 0.882 | 0.841 | 0.136 | 60 / 22 / 12 / 90 |
| Cleveland only | Logistic regression | 0.959 (0.905-0.998) | 0.885 | 0.839 | 0.929 | 0.881 | 0.084 | 28 / 5 / 2 / 26 |
| Cleveland only | Random forest | 0.952 (0.900-0.992) | 0.885 | 0.839 | 0.929 | 0.881 | 0.107 | 28 / 5 / 2 / 26 |
| Cleveland only | Gradient boosting | 0.956 (0.907-0.992) | 0.902 | 0.867 | 0.929 | 0.897 | 0.093 | 29 / 4 / 2 / 26 |
| Cleveland only | XGBoost | 0.960 (0.913-0.995) | 0.902 | 0.867 | 0.929 | 0.897 | 0.084 | 29 / 4 / 2 / 26 |

TN, FP, FN and TP are counts: correct negatives, false alarms, missed cases and correct positives.
The 95% intervals come from 2,000 resamples of the test rows. The Cleveland-only results use only 61 test rows from
one hospital, so they cannot be compared directly with the main results.

![ROC and calibration](model_evaluation/roc_and_calibration.png)

The plots on this page show the main variant with the flag, which is the one used to compare the models.

## Results per site (logistic regression, test rows)

| Site | Version | Records (with disease) | ROC-AUC (95% CI) | Recall | Brier | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- |
| Cleveland | saved model | 61 (28) | 0.960 (0.905-0.996) | 0.964 | 0.097 | 28 / 5 / 1 / 27 |
| Cleveland | with flag | 61 (28) | 0.957 (0.903-0.994) | 0.857 | 0.099 | 29 / 4 / 4 / 24 |
| Hungary | saved model | 58 (21) | 0.840 (0.722-0.942) | 0.714 | 0.155 | 30 / 7 / 6 / 15 |
| Hungary | with flag | 58 (21) | 0.839 (0.720-0.941) | 0.667 | 0.155 | 31 / 6 / 7 / 14 |
| Switzerland | saved model | 25 (23) | 0.761 (0.391-1.000) | 0.739 | 0.176 | 1 / 1 / 6 / 17 |
| Switzerland | with flag | 25 (23) | 0.761 (0.391-1.000) | 0.870 | 0.109 | 1 / 1 / 3 / 20 |
| VA Long Beach | saved model | 40 (30) | 0.740 (0.547-0.903) | 0.933 | 0.161 | 3 / 7 / 2 / 28 |
| VA Long Beach | with flag | 40 (30) | 0.773 (0.566-0.931) | 0.933 | 0.152 | 3 / 7 / 2 / 28 |

- **Switzerland cannot be judged.** Only 2 of its 25 test records are without disease, so the ROC-AUC interval is 0.391-1.000.
  Without the flag the model also misses more cases there (6 against 3).
- **VA Long Beach is weak:** 7 of 10 people without disease are wrongly flagged.
- **Cleveland is much better than the rest,** so the overall score hides large differences between hospitals.

## What drives the predictions

- **Permutation importance:** chest pain type matters most in all four models, then ST depression and cholesterol. Resting
  blood pressure and resting ECG add almost nothing. In this variant the importance of cholesterol includes its missing flag.
- **Logistic regression coefficients:** male sex, chest pain type 4 (no symptoms), the missing-cholesterol flag and exercise angina
  raise the prediction most. Chest pain type 2 lowers it most.
- These describe the model and this group of patients. They are not causes.

![Permutation importance](model_evaluation/permutation_importance.png)
![Logistic regression coefficients](model_evaluation/logistic_coefficients.png)
![SHAP, XGBoost](model_evaluation/shap_xgboost.png)

SHAP plots: [random forest](model_evaluation/shap_random_forest.png),
[gradient boosting](model_evaluation/shap_gradient_boosting.png), [XGBoost](model_evaluation/shap_xgboost.png).

## Using the model

```powershell
python -m models.cardiac_risk.train     # creates models/cardiac_risk/artifacts (not committed)
python -m models.cardiac_risk.predict   # example prediction
```

`predict_risk(features)` needs `age`, `sex` and `chest_pain_type`. The other seven features may be left out; they are filled with typical
training values and listed in `imputed_features`. Unknown names and out-of-range values raise `RiskInputError`.
Contributions are in log-odds, compared with an average training record.
Predictions are not stored: the database has no table for them yet.

## Limitations

- **Not for the general public.** Everyone in this data had been referred for heart examination, and 55% have disease. The predicted
  probabilities would be far too high for ordinary people.
- Small, old data: 920 records from the 1980s, about 21% women, ages 28-77. Ages outside that range are accepted but are extrapolation.
- New hospitals: ROC-AUC averages 0.812 on left-out sites, with 0.746 in Switzerland and 0.754 in VA Long Beach.
- Imputed values hide uncertainty. A prediction with many imputed features deserves less trust.

# ECG model: evaluation

> Research and educational prototype. Not a diagnostic tool.

Trained on 2026-12-21 with `python -m models.ecg.train`. All numbers come from
[ecg_metrics.json](model_evaluation/ecg_metrics.json); settings are in [ecg_model_card.json](model_evaluation/ecg_model_card.json).

## ECG result

On the 2,158 test ECGs (fold 10, 1,877 patients) the macro ROC-AUC is **0.928 (0.921-0.935)** and the macro F1 is **0.749**.
All five classes are right at once in 60.8% of ECGs.

| Class | ECGs with it | ROC-AUC (95% CI) | Threshold | Precision | Recall | F1 | TN / FP / FN / TP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| NORM (normal) | 963 | 0.947 (0.938-0.955) | 0.51 | 0.834 | 0.894 | 0.863 | 1024 / 171 / 102 / 861 |
| MI (heart attack) | 550 | 0.921 (0.908-0.932) | 0.38 | 0.755 | 0.733 | 0.744 | 1477 / 131 / 147 / 403 |
| STTC (ST/T change) | 521 | 0.939 (0.927-0.950) | 0.31 | 0.711 | 0.860 | 0.778 | 1455 / 182 / 73 / 448 |
| CD (conduction disturbance) | 496 | 0.927 (0.909-0.942) | 0.44 | 0.804 | 0.720 | 0.760 | 1575 / 87 / 139 / 357 |
| HYP (hypertrophy) | 262 | 0.908 (0.888-0.925) | 0.22 | 0.543 | 0.672 | 0.601 | 1748 / 148 / 86 / 176 |

- **MI:** 147 of 550 are missed.
- **HYP is the weakest class.** Almost half of its alarms are wrong.
- **Contradictions:** 101 ECGs are predicted as normal and as having a disease class. The cardiologists' labels do this for 51.
- 27 ECGs get no class at all.

![ECG results](model_evaluation/ecg_results.png)
![ECG confusion matrices](model_evaluation/ecg_confusion.png)

## ECG method

- **Data:** PTB-XL at 100 Hz. Folds 1-8 train (17,084 ECGs), fold 9 validates (2,146), fold 10 tests. No patient is in two folds.
  The 411 ECGs without a superclass are left out.
- **Signals:** 0.5-40 Hz band-pass. Each lead is scaled with training-fold statistics. Scaling each ECG by itself would remove the
  voltage differences that define hypertrophy.
- **Model:** five 1D convolution blocks, average pooling and dropout, with 540,485 parameters. One output per class, because an ECG
  can have several.
- **Training:** AdamW, seed 42. It stopped after 18 epochs and kept epoch 12, the best on fold 9 (macro ROC-AUC 0.930).
- **Time:** about 65 seconds per epoch on the CPU when the computer was otherwise idle, up to 6 minutes when it was busy.
- **Thresholds** give the best F1 on fold 9. Fold 10 was not used for any choice.
- The 95% intervals come from 1,000 resamples of the test patients.

## Does the model lean on age?

**Mostly not, but it is less sure that older people are normal.** The model never receives the age, but age can show in the signal.

| Age | ECGs | Macro ROC-AUC | Only-normal ECGs | Wrongly given a disease class |
| --- | --- | --- | --- | --- |
| Under 40 | 284 | 0.926 | 218 | 7.8% |
| 40-54 | 409 | 0.935 | 266 | 11.3% |
| 55-69 | 703 | 0.914 | 293 | 18.8% |
| 70 and over | 762 | 0.914 | 135 | 20.0% |

- Age alone reaches only 0.695, and the model averages 0.922 within age bands against 0.928 overall. So it does find disease among
  people of similar age.
- False alarms on normal ECGs rise with age, from 7.8% to 20.0%. Normal ECGs may really change with age, or
  the model may have learned that old means ill. These results cannot tell which.
- For people of 70 and over, MI (0.890) and HYP (0.886) are weaker than overall.
- Under 40 there are only 7 MI and 10 HYP cases, so those scores are unreliable.

## Heart rate and signal quality

- **Heart rate** matches the cardiologists' rhythm labels over all folds: median 48.9 for slow rhythm (SBRAD), 70.7 for normal (SR) and
  108.4 for fast (STACH). Individual heartbeats were not checked, because PTB-XL does not mark them.
- **Quality flags** mark 20% of ECGs, almost all for baseline jumps. The model is not worse on them (0.942 against 0.925), so
  a flag means "look at the recording", not "the prediction is wrong".

## Published results, for context

The [PTB-XL benchmark](https://github.com/helme/ecg_ptbxl_benchmarking) (Strodthoff et al., 2021, https://doi.org/10.1109/JBHI.2020.3022989)
reports macro ROC-AUCs of 0.921 to 0.930 for its neural networks on the same five classes. This model's 0.928 is in that range. It is not a
strict comparison, because filtering and the handling of ECGs may differ.

## Using the ECG model

```powershell
python scripts/download_ecg_100hz.py    # 511.5 MB
python -m models.ecg.dataset            # about 6 minutes
python -m models.ecg.train              # creates models/ecg/artifacts (not committed); --smoke for a quick trial
python -m models.ecg.evaluate           # writes the numbers and plots on this page
python -m models.ecg.predict 131        # example, by PTB-XL record number
```

`analyze_ecg(source)` takes a PTB-XL record number or the path of a WFDB recording. It returns a probability and yes/no per class,
heart rate, HRV, R-peak positions and quality flags. Predictions are not stored: the database has no table for them yet.

## ECG limitations

- One dataset, recorded 1989-1996 on one manufacturer's devices. Results on other devices or hospitals are unknown.
- The labels are cardiologists' readings, and some were never checked by a person.
- HRV comes from only 10 seconds, so SDNN and RMSSD are rough. Normal HRV measurements take 5 minutes or longer.
- The model knows five broad groups. It does not name rhythm problems such as atrial fibrillation.
- The probabilities were not checked for calibration.
