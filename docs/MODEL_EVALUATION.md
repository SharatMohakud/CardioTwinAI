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
