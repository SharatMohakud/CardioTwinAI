# CLAUDE.md - development rules for CardioTwin AI

CardioTwin AI is a research and educational decision-support prototype. It is NOT a medical diagnostic system.

## Environment
- Windows 10/11, PowerShell, VS Code, native Python venv in `.venv`.
- Never use WSL, Ubuntu or Linux terminal commands. All commands in docs must work in PowerShell.
- Activate: `.\.venv\Scripts\Activate.ps1`. Run tests: `python -m pytest`.
- Target Python 3.11 or 3.12.

## Working rules
1. Never implement the whole project at once. Work on one phase at a time.
2. Ask for approval before starting each major phase.
3. Inspect existing files before changing them. Do not overwrite working modules unnecessarily.
4. Modular, reusable, maintainable code. No unnecessary abstractions.
5. Write pytest tests for important functionality; run them and fix errors.
6. Never invent test results. Never silently skip errors. Report real output.
7. Keep `requirements.txt`, docs and `docs/PROGRESS_LOG.md` up to date each phase.
8. Explain major design decisions in the docs.
9. One meaningful Git commit per completed milestone.

## Data rules
- Use only verified, appropriately licensed public datasets. Document source, licence, counts, columns, limitations in `docs/DATASETS.md`.
- Do not assume different datasets share patient IDs. Do not merge unrelated datasets into one patient.
- Never fabricate records as real patient data. Synthetic records must be labelled (`is_synthetic = true`).
- Avoid data leakage: split by patient, fit preprocessing on training data only.
- Raw ECG arrays live in files (`data/processed/ecg/`), the database stores metadata and paths.
- Always distinguish measured data, model predictions and hypothetical simulations.

## Never commit
API keys, passwords, `.env`, private patient information, large datasets, model weights.

## Code style
Meaningful names, type hints, docstrings, exception handling, logging via `config.setup_logging`.

## Report for every module
Purpose, architecture, files created, dependencies, how to run, real test results, known limitations, next step.

## Phase plan
1 Setup | 2 Datasets + data engineering + DB schema | 3 EDA + features | 4 Risk models | 5 ECG deep learning |
6 Digital twin | 7 Monitoring agent + LangGraph routing | 8 FastAPI + PostgreSQL | 9 Streamlit dashboard | 10 Integration + deployment prep
