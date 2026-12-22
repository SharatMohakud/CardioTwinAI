"""CardioTwin AI dashboard (Streamlit). Talks only to the REST API.

Run from the project folder, with the API already running:
    .\\.venv\\Scripts\\python.exe -m streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run` puts only this folder on the import path; the shared modules live one level up.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from dashboard import ui  # noqa: E402

st.set_page_config(layout="wide", page_icon=":material/cardiology:")

PAGES = {
    "Overview": [
        st.Page("app_pages/overview.py", title="Executive overview", icon=":material/dashboard:", default=True,
                help="Patients, records, stored results and model quality at a glance."),
        st.Page("app_pages/patients.py", title="Patient management", icon=":material/group:",
                help="Browse and filter patients, see measurement history, add app patients and measurements."),
    ],
    "Analysis": [
        st.Page("app_pages/risk.py", title="Cardiac risk analysis", icon=":material/monitor_heart:",
                help="Predicted heart-disease risk from the latest measurements, with the factors behind it."),
        st.Page("app_pages/ecg.py", title="ECG analysis", icon=":material/ecg:",
                help="12-lead ECG viewer with R-peaks, model class probabilities, heart rate and uploads."),
        st.Page("app_pages/twin.py", title="Digital twin simulation", icon=":material/science:",
                help="The patient's twin with value sources, what-if scenarios and a sensitivity curve."),
        st.Page("app_pages/monitoring.py", title="Health monitoring", icon=":material/notifications_active:",
                help="Run the monitoring rules and see warning and critical events over time."),
        st.Page("app_pages/assistant.py", title="Multi-agent assistant", icon=":material/smart_toy:",
                help="Ask the rule-based agents a question and see the answer with every step they took."),
    ],
    "System": [
        st.Page("app_pages/models.py", title="Model performance", icon=":material/insights:",
                help="Test metrics, confusion matrices and evaluation figures of the risk and ECG models."),
        st.Page("app_pages/history.py", title="Agent execution history", icon=":material/history:",
                help="Logged agent runs with their steps, timings and errors."),
    ],
}

page = st.navigation(PAGES, position="sidebar")
ui.patient_selector()

st.title(page.title, icon=page.icon, anchor=False)
st.caption(ui.DISCLAIMER)
ui.show_flash()
page.run()
