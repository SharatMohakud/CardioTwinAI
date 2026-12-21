# Data splits

Written by `python scripts/make_splits.py`; do not edit by hand. The record ids are in
`data/processed/splits/` (not committed). The same data gives the same files, so the SHA-256
values below show whether a split has changed.

| File | SHA-256 |
| --- | --- |
| heart_disease_split.csv | `8100ee29b18dcd9aea26549e8eb3451a8c842c0327924217f3015b4b0ca22c08` |
| ptbxl_split.csv | `bf36776e318f68f736a1a5202b6e07cb902855de1295e34159a5493285f34b33` |

## UCI Heart Disease

80% train, 20% test, seed 42, stratified by site and target.
The Cleveland-only variant uses the Cleveland rows of this same split.
There is no separate validation set: Phase 4 should tune with cross-validation on the training rows.

| Site | Split | Records | With heart disease |
| --- | --- | --- | --- |
| all | train | 736 | 407 (55.3%) |
| all | test | 184 | 102 (55.4%) |
| cleveland | train | 242 | 111 (45.9%) |
| cleveland | test | 61 | 28 (45.9%) |
| hungary | train | 236 | 85 (36.0%) |
| hungary | test | 58 | 21 (36.2%) |
| switzerland | train | 98 | 92 (93.9%) |
| switzerland | test | 25 | 23 (92.0%) |
| va_long_beach | train | 160 | 119 (74.4%) |
| va_long_beach | test | 40 | 30 (75.0%) |

Exact duplicates are kept together:

| Records | Split |
| --- | --- |
| hungary-0102, hungary-0103 | train |
| va_long_beach-0140, va_long_beach-0188 | train |

## PTB-XL

Folds 1-8 train, 9 validation, 10 test. No patient is in more than one split.
A record can have several classes, so a row can add up to more than 100%.

| Split | Records | Patients | NORM | MI | STTC | CD | HYP | No class |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 17,418 | 15,023 | 7,596 (43.6%) | 4,379 (25.1%) | 4,186 (24.0%) | 3,907 (22.4%) | 2,119 (12.2%) | 334 (1.9%) |
| val | 2,183 | 1,942 | 955 (43.7%) | 540 (24.7%) | 528 (24.2%) | 495 (22.7%) | 268 (12.3%) | 37 (1.7%) |
| test | 2,198 | 1,904 | 963 (43.8%) | 550 (25.0%) | 521 (23.7%) | 496 (22.6%) | 262 (11.9%) | 40 (1.8%) |
