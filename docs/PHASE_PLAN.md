# Phase plan

The full plan with tasks and test gates for each phase is in the project's plan document.
Summary: each phase is built, tested in PowerShell, logged in PROGRESS_LOG.md, committed, and approved before the next one starts.

1. Architecture and environment setup
2. Dataset discovery, data engineering, PostgreSQL schema + Alembic
3. EDA and feature engineering (leak-free splits)
4. Cardiac risk prediction models (LR, RF, GB, XGBoost)
5. ECG deep learning (PTB-XL, 1D CNN, CPU first)
6. Digital twin simulation (measured / predicted / simulated labels)
7. Health monitoring agent + LangGraph routing + response aggregator
8. FastAPI backend + PostgreSQL integration
9. Streamlit dashboard (9 pages)
10. Integration, testing, Docker, CI, docs
