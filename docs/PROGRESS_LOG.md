# Development progress log

| Date | Phase | Status | Notes |
| --- | --- | --- | --- |
| 2026-12-21 | 1 - Architecture and environment setup | Done | Skeleton, config, logging, docs. 30 smoke tests passed on Windows, Python 3.11.9. |
| 2026-12-21 | 2 - Datasets, data engineering, database schema | Done | Download, cleaning, validation, schema, migration and loaders written. Real data loaded into PostgreSQL 18: 920 UCI clinical records, and 21,799 PTB-XL ECG records from 18,869 patients. Loading again added no duplicates, and no PTB-XL patient is in more than one fold. 56 tests passed, 0 failed, 0 skipped, including the PostgreSQL tests on a separate throwaway server. ECG waveforms are not downloaded (Phase 5). |
| 2026-12-21 | 3 - EDA, features and splits | Done | Two executed notebooks (docs/eda), feature pipeline with 3 variants, fixed splits: UCI 736 train / 184 test, PTB-XL 17,418 / 2,183 / 2,198. 89 tests passed, 0 failed, 0 skipped, including PostgreSQL on a throwaway server. 10 sample ECGs (100 Hz) downloaded for the plots in the ECG notebook; the other waveforms come in Phase 5. |
| 2026-12-21 | 4 - Cardiac risk models | Done | Four models tuned on training rows and compared on 3 feature variants. Saved: logistic regression without the missing-cholesterol flag, test ROC-AUC 0.875 (95% CI 0.820-0.921), recall 0.853. `predict_risk()` added. Weak at VA Long Beach; Switzerland cannot be judged. 125 tests passed, 0 failed, 0 skipped, including PostgreSQL on a throwaway server. |
